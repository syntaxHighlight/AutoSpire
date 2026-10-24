"""Online batch decoding retains legal complete-action distributions."""

from collections.abc import Callable
from dataclasses import replace

import pytest
import torch
from torch import Tensor, nn

import policy.complete_action as complete_action
import policy.crystal as crystal
from encoding.tensors import Vocabulary
from policy.inference_decode import decode_actions
from policy.scene_trace import SceneTraceConfig, SceneTracePolicy, TraceMemory, TraceStep
from tests.policy.test_batched_complete_actions import _examples
from tests.policy.test_crystal_policy import crystal_step


def _case() -> tuple[SceneTracePolicy, list[TraceStep]]:
    torch.manual_seed(177)
    torch.set_num_threads(2)
    steps = [step for step in _examples()[0] if not step.space.terminal]
    steps.append(crystal_step())
    config = SceneTraceConfig(
        Vocabulary.from_observations([step.observation for step in steps]),
        dimension=16, heads=2, summary_tokens=2, trace_heads=2,
        scene_layers=1, trace_layers=1, scene_loops=1, trace_loops=1,
    )
    return SceneTracePolicy(config).eval(), steps


def _hidden(model: SceneTracePolicy, memory: TraceMemory) -> Tensor:
    outputs = []
    for index in range(len(memory.trajectories)):
        view = memory.prefix(index, 1)
        inputs, _ = model._sequence_row(view, 0, ())
        output = model.trace(inputs[None], torch.zeros((1, len(inputs)), dtype=torch.bool,
                                                       device=model.device))
        outputs.append(output[0, -1])
    return torch.stack(outputs)


@pytest.mark.parametrize('amp', [False, True])
def test_batch_decoder_matches_scalar_greedy_and_probability_recomputation(amp: bool) -> None:
    model, steps = _case()
    with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16, enabled=amp):
        memory = model.encode([[step] for step in steps])
        hidden = _hidden(model, memory)
        expected = []
        for index in range(len(steps)):
            view = memory.prefix(index, 1)
            inputs, _ = model._sequence_row(view, 0, ())
            action, probability = model._decode_complete_action(
                view, len(inputs), None, hidden[index:index + 1, None], sample=False)
            expected.append((action, probability))
        projections: list[int] = []

        def capture(module: nn.Module, args: tuple[object, ...], output: object) -> None:
            assert isinstance(output, Tensor)
            projections.append(output.shape[0])

        hook = model.action_head.objects.register_forward_hook(capture)
        actions, probabilities = decode_actions(
            model, memory, [row[-1] for row in memory.scene_indices], hidden,
            sample=False, generators=[None] * len(steps))
        hook.remove()
        assert projections == [len(steps)]
        if not amp:
            assert actions == [action for action, _ in expected]
        else:
            for index, (actual, (reference, _)) in enumerate(zip(actions, expected, strict=True)):
                if actual != reference:
                    position = next(i for i, pair in enumerate(zip(actual, reference))
                                    if pair[0] != pair[1])
                    scores = model.score(memory.prefix(index, 1), [actual[:position]],
                                         [steps[index].space])
                    logits = scores.logits[0]
                    assert float(logits.max() - logits[scores.tokens[0].index(actual[position])]) < 0.02
        atol, rtol = (0.02, 0.02) if amp else (2e-6, 2e-5)
        torch.testing.assert_close(probabilities, torch.stack([probability for _, probability in expected]),
                                   atol=atol, rtol=rtol)
        torch.testing.assert_close(probabilities, model.log_prob(memory, actions), atol=atol, rtol=rtol)
        assert not probabilities.requires_grad
        for step, action in zip(steps, actions, strict=True):
            step.space.command(action, revision=step.space.revision)


@pytest.mark.parametrize('amp', [False, True])
def test_batch_sampling_has_isolated_generators_and_matching_log_prob(amp: bool) -> None:
    model, steps = _case()
    generators = [torch.Generator().manual_seed(100 + index) for index in range(len(steps))]
    before = [generator.get_state() for generator in generators]
    with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16, enabled=amp):
        memory = model.encode([[step] for step in steps])
        hidden = _hidden(model, memory)
        scenes = [row[-1] for row in memory.scene_indices]
        actions, probabilities = decode_actions(model, memory, scenes, hidden,
                                                 sample=True, generators=generators)
        states = [generator.get_state() for generator in generators]
        for generator, state in zip(generators, before, strict=True):
            generator.set_state(state)
        order = list(reversed(range(len(steps))))
        reordered, reordered_probabilities = decode_actions(
            model, memory, [scenes[index] for index in order], hidden[order],
            sample=True, generators=[generators[index] for index in order])
        assert reordered == [actions[index] for index in order]
        torch.testing.assert_close(reordered_probabilities, probabilities[order])
        assert all(torch.equal(generator.get_state(), state)
                   for generator, state in zip(generators, states, strict=True))
        torch.testing.assert_close(probabilities, model.log_prob(memory, actions),
                                   atol=0.02 if amp else 2e-6, rtol=0.02 if amp else 2e-5)


def test_forced_decision_does_not_consume_sampling_randomness() -> None:
    model, steps = _case()
    original = steps[0]
    action = next(iter(original.space.commands))
    from game.actions import ActionSpace

    forced = replace(original, space=ActionSpace('forced-only', {action: original.space.commands[action]}),
                     action=action, structure=None, demonstration=None)
    generator = torch.Generator().manual_seed(17)
    before = generator.get_state()
    with torch.no_grad():
        memory = model.encode([[forced]])
        actions, probabilities = decode_actions(model, memory, [memory.scene_indices[0][-1]],
                                                 _hidden(model, memory), sample=True,
                                                 generators=[generator])
    assert actions == [action]
    assert float(probabilities[0]) == 0
    assert torch.equal(before, generator.get_state())


def test_batched_crystal_encoder_preserves_rows_and_components() -> None:
    model, _ = _case()
    steps = [crystal_step(), crystal_step(), crystal_step(width=2, height=2)]
    memory = model.encode([[step] for step in steps])
    layouts = [layout for layout in memory.crystals if layout is not None]
    summaries, objects = model.crystal_encoder.forward_batch(layouts, model.scene)
    for index, layout in enumerate(layouts):
        expected_summary, expected_objects = model.crystal_encoder(layout, model.scene)
        torch.testing.assert_close(summaries[index], expected_summary[0], atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(objects[index], expected_objects, atol=1e-6, rtol=1e-5)
    references = [next(iter(layout.clicks)) for layout in layouts]
    anchor = summaries
    actual = model.crystal_head.action_components_batch(layouts, references, anchor)
    expected = torch.stack([model.crystal_head.action_components(layout, reference, anchor)
                            for layout, reference in zip(layouts, references, strict=True)])
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize('amp', [False, True])
def test_inference_tensor_stages_compile_and_match_eager(
    amp: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: set[str] = set()

    def compile_stage[**P, R](function: Callable[P, R], *,
                              device: torch.device) -> Callable[P, R]:
        compiled: Callable[P, R] = torch.compile(function, backend='aot_eager',
                                                fullgraph=True, dynamic=True)

        def run(*args: P.args, **kwargs: P.kwargs) -> R:
            calls.add(function.__name__)
            return compiled(*args, **kwargs)

        return run

    monkeypatch.setattr(complete_action, 'compile_inference_function', compile_stage)
    monkeypatch.setattr(crystal, 'compile_inference_function', compile_stage)
    model, steps = _case()
    from game.actions import ActionSpace

    last = steps[-1]
    steps[-1] = replace(last, space=ActionSpace('crystal-only', {
        path: command for path, command in last.space.commands.items() if path[0] == 'choose_option'
    }), structure=None, demonstration=None)
    with torch.inference_mode(), torch.autocast('cpu', dtype=torch.bfloat16, enabled=amp):
        memory = model.encode([[step] for step in steps])
        hidden = _hidden(model, memory)
        original = hidden.clone()
        scenes = [row[-1] for row in memory.scene_indices]
        expected, expected_probabilities = decode_actions(
            model, memory, scenes, hidden, sample=True,
            generators=[torch.Generator().manual_seed(index) for index in range(len(steps))])
        model.action_head.set_inference_compilation(True)
        model.crystal_head.set_inference_compilation(True)
        actual, probabilities = decode_actions(
            model, memory, scenes, hidden, sample=True,
            generators=[torch.Generator().manual_seed(index) for index in range(len(steps))])
        assert actual == expected
        torch.testing.assert_close(probabilities, expected_probabilities,
                                   atol=0.02 if amp else 2e-6, rtol=0.02 if amp else 2e-5)
        torch.testing.assert_close(hidden, original, rtol=0, atol=0)
    assert {'_prepare_batch', '_read_batch', '_scores_batch', 'advance', '_distribution_batch'} <= calls


def test_objectless_batch_decoder_uses_only_symbol_candidates() -> None:
    model, steps = _case()
    step = steps[3]
    assert not step.space.structure.references
    with torch.no_grad():
        memory = model.encode([[step], [step]])
        empty = memory.objects[0].new_empty((0, memory.objects[0].shape[-1]))
        memory = replace(memory, objects=(empty, empty), references=((), ()))
        hidden = _hidden(model, memory)
        actions, probabilities = decode_actions(
            model, memory, [row[-1] for row in memory.scene_indices], hidden,
            sample=True, generators=[torch.Generator().manual_seed(3), torch.Generator().manual_seed(5)])
        torch.testing.assert_close(probabilities, model.log_prob(memory, actions))
        assert all(len(action) == 1 for action in actions)
