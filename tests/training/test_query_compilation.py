"""Query compilation is a runtime option and never changes checkpoint weights."""

import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from game.actions import ActionSpace
from policy.scene_trace import SceneTracePolicy
from tests.training.test_value_training import _case
from training.config import effective_compile_targets, parse_args, resolved_config
from training.trainer import update


def test_query_compilation_is_explicit_and_config_roundtrips(tmp_path: Path) -> None:
    assert not parse_args(['--set', f'data.dataset={tmp_path}']).compile_query_head
    assert 'query_head' in effective_compile_targets(parse_args([]))
    enabled = parse_args(['--set', f'data.dataset={tmp_path}',
        '--set', 'runtime.compile_targets=[query_head]'])
    assert effective_compile_targets(enabled) == ['query_head']
    config = tmp_path / 'training.yaml'
    config.write_text(json.dumps(resolved_config(enabled)))
    restored = parse_args(['--config', str(config)])
    assert effective_compile_targets(restored) == ['query_head']
    assert resolved_config(restored) == resolved_config(enabled)
    assert effective_compile_targets(parse_args(
        ['--config', str(config), '--set', 'runtime.compile_targets=[]'])) == []


def test_runtime_compilation_keeps_original_state_dict_and_model_config(tmp_path: Path) -> None:
    model, _ = _case()
    before = {name: value.clone() for name, value in model.state_dict().items()}
    model.set_query_compilation(True)
    assert model.state_dict().keys() == before.keys()

    model.save_pretrained(tmp_path / 'model')
    config = json.loads((tmp_path / 'model/config.json').read_text())
    assert 'compile_query_head' not in config
    restored = SceneTracePolicy.from_pretrained(tmp_path / 'model')
    assert restored.state_dict().keys() == before.keys()
    for name, value in restored.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)
    model.set_query_compilation(False)
    assert model.state_dict().keys() == before.keys()


def test_bf16_inductor_matches_eager_gradients_with_backward_outside_autocast() -> None:
    from tests.policy.test_batched_complete_actions import _examples, _models

    rows = _examples()
    compiled, _ = _models(rows)
    eager = SceneTracePolicy(compiled.policy_config)
    eager.load_state_dict(compiled.state_dict())
    compiled.set_query_compilation(True)
    results = []
    for model in (eager, compiled):
        with torch.autocast('cpu', dtype=torch.bfloat16):
            result = model.supervise(model.encode(rows))
        # This is the production trainer contract: AMP covers forward only.
        (result.loss + result.value_loss).backward()
        results.append(result)
    torch.testing.assert_close(results[1].scores.logits, results[0].scores.logits,
                               atol=0.003, rtol=0.02)
    for (name, actual), (_, expected) in zip(compiled.named_parameters(),
                                             eager.named_parameters(), strict=True):
        assert (actual.grad is None) == (expected.grad is None), name
        if actual.grad is not None and expected.grad is not None:
            torch.testing.assert_close(actual.grad, expected.grad, atol=0.003, rtol=0.02,
                                       msg=lambda message: f'{name}: {message}')


def test_public_supervision_reuses_fixed_stage_capacities_for_actual_context_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.policy.test_batched_complete_actions import _models
    from tests.policy.test_complete_actions import ordinary_target_step

    type QueryFunction = Callable[[torch.Tensor, torch.Tensor, torch.Tensor,
                                   torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
                                   torch.Tensor, torch.Tensor, tuple[bool, bool]], torch.Tensor]
    signatures: list[tuple[tuple[int, ...], ...]] = []

    def inspect_compile(function: QueryFunction, *, backend: str, fullgraph: bool,
                        dynamic: bool, options: dict[str, bool] | None = None) -> QueryFunction:
        assert backend == 'inductor' and fullgraph and dynamic

        def run(context: torch.Tensor, objects: torch.Tensor, valid: torch.Tensor,
                paths: torch.Tensor, stages: torch.Tensor, active: torch.Tensor,
                candidates: torch.Tensor, source_tokens: torch.Tensor, source_slots: torch.Tensor,
                enabled: tuple[bool, bool]) -> torch.Tensor:
            signatures.append(tuple(tuple(value.shape) for value in (
                context, objects, valid, paths, stages, active, candidates, source_tokens, source_slots)))
            return function(context, objects, valid, paths, stages, active, candidates,
                            source_tokens, source_slots, enabled)

        return run

    monkeypatch.setattr(torch, 'compile', inspect_compile)
    step, _, _, _, _ = ordinary_target_step()
    model, _ = _models([[step]])
    model.set_query_compilation(True)
    for count in (3, 4):
        result = model.supervise(model.encode([[step] * count]))
        assert result.action_count == count
        assert torch.isfinite(result.loss)
    assert len(signatures) == 2
    assert signatures[0] == signatures[1]
    assert signatures[0][3] == (4, 2, 2)  # context/request capacities and two incoming tokens
    assert signatures[0][7] == (4, 2)  # one operation prefix plus masked dynamic padding


@pytest.mark.parametrize('precision', ['fp32', 'bf16'])
@pytest.mark.parametrize('checkpointing', [False, True])
@pytest.mark.parametrize('compiled', [False, True])
def test_task_masks_and_microbatch_reduction_with_optional_compilation(
    monkeypatch: pytest.MonkeyPatch, precision: str,
    checkpointing: bool, compiled: bool,
) -> None:
    # AOTAutograd exercises graph capture and real public updates portably.
    # Actual Inductor performance/correctness is measured separately on MPS;
    # aot_eager here is a numerical CI backend, never a performance claim.
    compile_tensor = torch.compile
    type QueryFunction = Callable[[torch.Tensor, torch.Tensor, torch.Tensor,
                                   torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
                                   torch.Tensor, torch.Tensor, tuple[bool, bool]], torch.Tensor]

    def ci_compile(function: QueryFunction, *, backend: str, fullgraph: bool,
                   dynamic: bool, options: dict[str, bool] | None = None) -> QueryFunction:
        assert backend == 'inductor' and fullgraph and dynamic
        assert options is None  # These numerical tests run on CPU.
        return compile_tensor(function, backend='aot_eager', fullgraph=fullgraph, dynamic=dynamic)

    monkeypatch.setattr(torch, 'compile', ci_compile)
    model, examples = _case()
    divided = SceneTracePolicy(model.policy_config)
    divided.load_state_dict(model.state_dict())
    for policy in (model, divided):
        policy.set_activation_checkpointing(checkpointing)
        policy.set_query_compilation(compiled)
    step, victory = examples[0]
    assert step.action is not None
    forced = replace(step, space=ActionSpace('forced', {step.action: step.space.command(
        step.action, revision=step.space.revision)}))
    # Each microbatch below has a different available supervision combination.
    traces = ((forced, victory), examples[2], examples[1][1:], (forced,))
    before = {name: value.clone() for name, value in model.state_dict().items()}
    reference = SceneTracePolicy(model.policy_config)
    reference.load_state_dict(before)
    reference.set_activation_checkpointing(checkpointing)
    expected = update(reference, [torch.optim.SGD(reference.parameters(), lr=0.01)], [list(traces)],
                      precision=precision)
    whole = update(model, [torch.optim.SGD(model.parameters(), lr=0.01)], [list(traces)],
                   precision=precision)
    partitioned = update(divided, [torch.optim.SGD(divided.parameters(), lr=0.01)],
                         ([trace] for trace in traces), precision=precision)
    assert whole['updated'] == partitioned['updated'] == 1
    assert whole['effective_actions'] == partitioned['effective_actions'] == 4
    assert whole['value_count'] == partitioned['value_count'] == 2
    assert whole['value_position_count'] == partitioned['value_position_count'] == 3
    tolerance = 0.02 if precision == 'bf16' else 2e-5
    for key in ('action_loss', 'value_loss', 'loss', 'grad_norm'):
        assert partitioned[key] == pytest.approx(whole[key], rel=tolerance, abs=tolerance / 10)
        assert whole[key] == pytest.approx(expected[key], rel=tolerance, abs=tolerance / 10)
    delta = torch.cat([(value - before[name]).flatten()
                       for name, value in model.state_dict().items()])
    error = torch.cat([(value - divided.state_dict()[name]).flatten()
                       for name, value in model.state_dict().items()])
    assert error.norm() < (0.05 if precision == 'bf16' else 1e-4) * delta.norm()
    compiled_error = torch.cat([(value - reference.state_dict()[name]).flatten()
                                for name, value in model.state_dict().items()])
    assert compiled_error.norm() < (0.05 if precision == 'bf16' else 1e-4) * delta.norm()
    assert all(parameter.dtype == torch.float32 for parameter in model.parameters())
    skipped = update(divided, [torch.optim.SGD(divided.parameters(), lr=0.01)], [[(forced,)]],
                     precision=precision)
    assert skipped['updated'] == 0 and skipped['loss'] == 0
