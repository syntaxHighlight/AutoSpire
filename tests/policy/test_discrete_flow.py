"""Probability-path contracts for the structured discrete Flow policy."""

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from encoding.tensors import Vocabulary
from game.actions import ActionSpace, CardSelection
from policy.discrete_flow import FlowLayout, bounded_transition, conditional_path, endpoint_rates
from policy.flow_policy import decode_flow_actions
from policy.scene_trace import PolicySession, SceneTracePolicy
from tests.policy.test_complete_action_distribution import selection
from tests.policy.test_complete_actions import ordinary_target_step
from tests.policy.test_crystal_policy import crystal_step
from tests.policy.test_scene_trace import policy


def test_linear_path_and_generator_obey_two_category_worked_example() -> None:
    # Uniform source and endpoint 1: p(.25)=(.375,.625). At x=0,
    # a posterior (.25,.75) induces outgoing rate 1 and diagonal -1.
    path = conditional_path(torch.tensor([0.5, 0.5]), 1, 0.25)
    torch.testing.assert_close(path, torch.tensor([0.375, 0.625]))
    rate = endpoint_rates(torch.tensor([0.25, 0.75]), 0, 0.25)
    torch.testing.assert_close(rate, torch.tensor([-1.0, 1.0]))
    assert float(rate.sum()) == 0
    # The frozen generator's exponential remains a probability even for steps
    # for which naive Euler would assign negative mass to the current class.
    transition = bounded_transition(torch.tensor([0.25, 0.75]), 0, 0.9, 0.5)
    torch.testing.assert_close(transition, torch.tensor([0.25505346, 0.74494654]))
    assert bool((transition >= 0).all())
    torch.testing.assert_close(transition.sum(), torch.tensor(1.0))


def test_flow_trains_all_decisions_and_session_commits_one_legal_action() -> None:
    step, _, second, target, _ = ordinary_target_step()
    model = SceneTracePolicy(replace(policy(step).policy_config, action_mode='flow'))
    alternative = replace(step, action=('play_card', second, target))
    features = model.decision_features(model.encode([[step, alternative]]))
    result = model.flow_supervision(features, generator=torch.Generator().manual_seed(8))
    assert result.action_count == 2
    assert result.per_action_loss.shape == (2,)
    assert result.slot_count >= 6
    result.loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert model.flow_head is not None
    assert any(p.grad is not None for p in model.flow_head.parameters())
    action_vectors = model.encode_current_actions(features)
    assert action_vectors.shape == features.states.shape
    assert not torch.allclose(action_vectors[0], action_vectors[1])
    model.eval()
    session = PolicySession(model, seed=9)
    for expected in (1, 2):
        action, score = session.sample(step.observation, step.space)
        step.space.command(action, revision=step.space.revision)
        assert torch.isfinite(score)
        assert session.history_length == expected
        assert session.flow_fallback_count == 0
    before = session.generator.get_state()
    action = session.act(step.observation, step.space)
    step.space.command(action, revision=step.space.revision)
    assert not torch.equal(before, session.generator.get_state())


def test_short_and_long_selection_both_supervise_scene_capacity_pad() -> None:
    source, original = selection()
    assert original.space.selection is not None
    candidates = dict(list(original.space.selection.candidates.items())[:2])
    refs = tuple(candidates)
    space = ActionSpace('flow-length', {}, CardSelection(candidates, 0, 2, True))
    short = replace(original, space=space, action=('select_cards', 'finish'))
    long = replace(short, action=('select_cards', *refs, 'finish'))
    model = SceneTracePolicy(replace(source.policy_config, action_mode='flow'))
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    features = model.decision_features(model.encode([[short], [long]]))
    weights = torch.tensor([2.0, 0.5], requires_grad=True)
    result = model.flow_supervision(features, action_weights=weights,
                                    generator=torch.Generator().manual_seed(3))
    # Four scene slots: fixed operation plus three four-category slots. Short's
    # two PAD targets have exactly the same denominator as long's two objects.
    expected = torch.tensor(1.03972077084)
    torch.testing.assert_close(result.per_action_loss, expected.expand(2))
    torch.testing.assert_close(result.loss, expected * 1.25)
    assert result.slot_count == 8
    assert result.endpoint_slot_count == 6  # Fixed operation does not count.
    assert result.endpoint_action_count == 2
    assert result.endpoint_correct_slots.item() == 1
    assert result.endpoint_correct_actions.item() == 0
    result.loss.backward()
    assert weights.grad is None


def test_flow_endpoint_prediction_conditions_earlier_and_later_slots_jointly() -> None:
    step, first, second, target, other = ordinary_target_step()
    model = SceneTracePolicy(replace(policy(step).policy_config, action_mode='flow')).eval()
    features = model.decision_features(model.encode([[step]]))
    layout = FlowLayout.from_scene(step.space.structure)
    noisy = layout.tokens(step.action)
    altered_target = list(noisy)
    altered_target[layout.roles.index('target')] = other
    left = model.flow_endpoint_logits(features, [noisy], torch.tensor([0.4]))[0]
    right = model.flow_endpoint_logits(features, [tuple(altered_target)], torch.tensor([0.4]))[0]
    source = layout.roles.index('source')
    first_index, second_index = layout.domains[source].index(first), layout.domains[source].index(second)
    assert not torch.allclose(left[source, first_index] - left[source, second_index],
                              right[source, first_index] - right[source, second_index])
    altered_source = list(noisy)
    altered_source[source] = second
    after = model.flow_endpoint_logits(features, [tuple(altered_source)], torch.tensor([0.4]))[0]
    target_slot = layout.roles.index('target')
    one, two = layout.domains[target_slot].index(target), layout.domains[target_slot].index(other)
    assert not torch.allclose(left[target_slot, one] - left[target_slot, two],
                              after[target_slot, one] - after[target_slot, two])
    # Changing the current supervised action changes Q's action vector, while
    # the actor's state and scene-determined domains remain identical.
    changed = model.decision_features(model.encode([[replace(step, action=('play_card', second, other))]]))
    torch.testing.assert_close(features.states, changed.states)
    assert not torch.allclose(model.encode_current_actions(features), model.encode_current_actions(changed))


def test_current_action_projects_only_the_referenced_object_rows() -> None:
    step, _, _, _, _ = ordinary_target_step()
    crystal = crystal_step()
    objectless = replace(step, space=ActionSpace('forced', {
        ('end_turn',): {'cmd': 'action', 'action': 'end_turn', 'args': {}}}),
        action=('end_turn',))
    model = SceneTracePolicy(replace(policy(step).policy_config, action_mode='flow',
        vocabulary=Vocabulary.from_observations([step.observation, crystal.observation])))
    features = model.decision_features(model.encode([[step], [crystal], [objectless], [step]]))
    assert model.q_action_encoder is not None
    projected_rows: list[int] = []

    def count_rows(module: torch.nn.Module, inputs: tuple[object, ...]) -> None:
        value = inputs[0]
        assert isinstance(value, torch.Tensor)
        projected_rows.append(value.numel() // value.shape[-1])

    handle = model.q_action_encoder.objects.register_forward_pre_hook(count_rows)
    try:
        vectors = model.encode_current_actions(features)
    finally:
        handle.remove()
    assert projected_rows == [4]  # Two source/target pairs; crystal/forced use no object rows.
    expected = torch.cat([model.encode_current_actions(replace(features,
        locations=(features.locations[index],), scenes=(scene,), states=features.states[index:index + 1]))
        for index, scene in enumerate(features.scenes)])
    torch.testing.assert_close(vectors, expected)
    parameters = tuple(model.parameters())
    left = torch.autograd.grad(vectors.square().sum(), parameters, retain_graph=True, allow_unused=True)
    right = torch.autograd.grad(expected.square().sum(), parameters, allow_unused=True)
    for actual, reference in zip(left, right, strict=True):
        torch.testing.assert_close(actual, reference, atol=2e-5, rtol=2e-4)


def test_endpoint_batch_projects_each_scene_bank_once_and_matches_single_decisions() -> None:
    step, _, _, _, _ = ordinary_target_step()
    crystal = crystal_step()
    model = SceneTracePolicy(replace(policy(step).policy_config, action_mode='flow',
        vocabulary=Vocabulary.from_observations([step.observation, crystal.observation])))
    features = model.decision_features(model.encode([[step], [crystal], [step]]))
    layouts = [FlowLayout.from_scene(item.space.structure, features.memory.crystals[scene])
               for item, scene in zip((step, crystal, step), features.scenes, strict=True)]
    noisy = [layout.tokens(item.action) for layout, item in zip(layouts, (step, crystal, step), strict=True)]
    times = torch.tensor([0.2, 0.4, 0.8])
    assert model.flow_head is not None
    projected_rows: list[int] = []

    def count_rows(module: torch.nn.Module, inputs: tuple[object, ...]) -> None:
        value = inputs[0]
        assert isinstance(value, torch.Tensor)
        projected_rows.append(value.numel() // value.shape[-1])

    handle = model.flow_head.objects.register_forward_pre_hook(count_rows)
    try:
        actual = model.flow_endpoint_logits(features, noisy, times)
    finally:
        handle.remove()
    assert projected_rows == [len(layouts) * max(len(features.memory.objects[scene])
                                                for scene in features.scenes)]
    expected = [model.flow_endpoint_logits(replace(features, locations=(features.locations[index],),
        scenes=(scene,), states=features.states[index:index + 1]), [noisy[index]], times[index:index + 1])[0]
        for index, scene in enumerate(features.scenes)]
    for left, right in zip(actual, expected, strict=True):
        torch.testing.assert_close(left, right)
    parameters = tuple(model.parameters())
    left_gradient = torch.autograd.grad(sum(row[torch.isfinite(row)].square().sum() for row in actual),
                                        parameters, retain_graph=True, allow_unused=True)
    right_gradient = torch.autograd.grad(sum(row[torch.isfinite(row)].square().sum() for row in expected),
                                         parameters, allow_unused=True)
    for left, right in zip(left_gradient, right_gradient, strict=True):
        torch.testing.assert_close(left, right, atol=2e-5, rtol=2e-4)


def test_batched_flow_ce_preserves_per_action_slot_means_pad_and_gradients(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, original = selection()
    assert original.space.selection is not None
    candidates = dict(list(original.space.selection.candidates.items())[:2])
    refs = tuple(candidates)
    space = ActionSpace('mixed-capacity', {}, CardSelection(candidates, 0, 2, True))
    short = replace(original, space=space, action=('select_cards', 'finish'))
    long = replace(short, action=('select_cards', *refs, 'finish'))
    ordinary, _, _, _, _ = ordinary_target_step()
    forced = replace(ordinary, space=ActionSpace('forced', {
        ('end_turn',): {'cmd': 'action', 'action': 'end_turn', 'args': {}}}),
        action=('end_turn',))
    crystal = crystal_step()
    steps = (short, ordinary, crystal, long, forced)
    model = SceneTracePolicy(replace(source.policy_config, action_mode='flow',
        vocabulary=Vocabulary.from_observations([step.observation for step in steps])))
    features = model.decision_features(model.encode([[step] for step in steps]))
    generator = torch.Generator().manual_seed(51)
    weights = torch.tensor([2., 0., 0.5, 1.25, 1.], requires_grad=True)
    cross_entropy = torch.nn.functional.cross_entropy
    calls = 0

    def counted(input: torch.Tensor, target: torch.Tensor, *, reduction: str = 'mean',
                ignore_index: int = -100) -> torch.Tensor:
        nonlocal calls
        calls += 1
        return cross_entropy(input, target, reduction=reduction, ignore_index=ignore_index)

    with monkeypatch.context() as patch:
        patch.setattr(torch.nn.functional, 'cross_entropy', counted)
        result = model.flow_supervision(features, action_weights=weights, generator=generator)
    assert calls == 1
    # Independent per-decision reference retains the previous slot-mean definition,
    # including structural PAD, while scene-external slots never enter the mean.
    reference_generator = torch.Generator().manual_seed(51)
    times = torch.rand(len(steps), generator=reference_generator)
    targets = []
    noisy = []
    for index, (step, scene) in enumerate(zip(steps, features.scenes, strict=True)):
        layout = FlowLayout.from_scene(step.space.structure, features.memory.crystals[scene])
        target = layout.target(step.action)
        targets.append(target)
        noise = [int(torch.randint(len(domain), (), generator=reference_generator))
                 for domain in layout.domains]
        use_endpoint = torch.rand(len(target), generator=reference_generator) < times[index]
        noisy.append(tuple(domain[label if bool(use) else source] for domain, label, source, use
                           in zip(layout.domains, target, noise, use_endpoint, strict=True)))
    rows = model.flow_endpoint_logits(features, noisy, times)
    expected = torch.stack([cross_entropy(row, torch.tensor(target))
                            for row, target in zip(rows, targets, strict=True)])
    correct_slots = correct_actions = eligible_slots = eligible_actions = 0
    for step, row, target, scene in zip(steps, rows, targets, features.scenes, strict=True):
        layout = FlowLayout.from_scene(step.space.structure, features.memory.crystals[scene])
        choices = [slot for slot, domain in enumerate(layout.domains) if len(domain) > 1]
        matches = [int(row[slot].argmax()) == target[slot] for slot in choices]
        correct_slots += sum(matches)
        correct_actions += bool(matches) and all(matches)
        eligible_slots += len(matches)
        eligible_actions += bool(matches)
    assert result.endpoint_slot_count == eligible_slots
    assert result.endpoint_action_count == eligible_actions == len(steps) - 1
    assert result.endpoint_correct_slots.item() == correct_slots
    assert result.endpoint_correct_actions.item() == correct_actions
    assert not result.endpoint_correct_slots.requires_grad
    assert not result.endpoint_correct_actions.requires_grad
    torch.testing.assert_close(result.per_action_loss, expected)
    torch.testing.assert_close(result.loss, (expected * weights.detach()).mean())
    assert torch.equal(generator.get_state(), reference_generator.get_state())
    parameters = tuple(model.parameters())
    left = torch.autograd.grad(result.loss, (*parameters, weights), retain_graph=True,
                               allow_unused=True)
    right = torch.autograd.grad((expected * weights.detach()).mean(), parameters, allow_unused=True)
    assert left[-1] is None
    for actual, reference in zip(left[:-1], right, strict=True):
        torch.testing.assert_close(actual, reference, atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize('sample', [False, True])
def test_flow_batch_normalizes_once_per_step_and_preserves_slotwise_random_draws(
    monkeypatch: pytest.MonkeyPatch, sample: bool,
) -> None:
    source, choice = selection()
    ordinary, _, _, _, _ = ordinary_target_step()
    crystal = crystal_step()
    steps = (choice, ordinary, crystal)
    model = SceneTracePolicy(replace(source.policy_config, action_mode='flow', flow_steps=4,
        vocabulary=Vocabulary.from_observations([step.observation for step in steps]))).eval()
    features = model.decision_features(model.encode([[step] for step in steps]))
    generators = [torch.Generator().manual_seed(seed) for seed in (31, 47, 59)]
    reference_generators = [torch.Generator().manual_seed(seed) for seed in (31, 47, 59)]
    layouts = [FlowLayout.from_scene(step.space.structure, features.memory.crystals[scene])
               for step, scene in zip(steps, features.scenes, strict=True)]
    softmax, log_softmax = torch.Tensor.softmax, torch.Tensor.log_softmax
    calls = [0, 0]

    def counted_softmax(value: torch.Tensor, dim: int, *,
                        dtype: torch.dtype | None = None) -> torch.Tensor:
        calls[0] += 1
        return softmax(value, dim, dtype=dtype)

    def counted_log_softmax(value: torch.Tensor, dim: int, *,
                            dtype: torch.dtype | None = None) -> torch.Tensor:
        calls[1] += 1
        return log_softmax(value, dim, dtype=dtype)

    with monkeypatch.context() as patch, torch.no_grad():
        patch.setattr(torch.Tensor, 'softmax', counted_softmax)
        patch.setattr(torch.Tensor, 'log_softmax', counted_log_softmax)
        actual = decode_flow_actions(model, features.memory, features.scenes, features.states,
                                     sample=sample, generators=generators)
    assert calls == [model.policy_config.flow_steps - 1, 1]
    # Slotwise CPU reference uses each session's generator in the original order,
    # including initial noise, every CTMC transition, and optional final Gumbels.
    noisy = [tuple(domain[int(torch.randint(len(domain), (), generator=generator))]
                   for domain in layout.domains)
             for layout, generator in zip(layouts, reference_generators, strict=True)]
    with torch.no_grad():
        for index in range(model.policy_config.flow_steps):
            time = index / model.policy_config.flow_steps
            rows = model.flow_endpoint_logits(features, noisy, torch.full((len(layouts),), time))
            if index == model.policy_config.flow_steps - 1:
                break
            updated = []
            for layout, row, current, generator in zip(layouts, rows, noisy, reference_generators, strict=True):
                probabilities = row.softmax(-1)
                updated.append(tuple(domain[int(torch.multinomial(bounded_transition(
                    probabilities[slot, :len(domain)], domain.index(current[slot]), time,
                    1 / model.policy_config.flow_steps), 1, generator=generator))]
                    for slot, domain in enumerate(layout.domains)))
            noisy = updated
    expected_actions = []
    expected_scores = []
    for layout, row, generator in zip(layouts, rows, reference_generators, strict=True):
        posterior = row.log_softmax(-1)
        scores = posterior
        if sample:
            uniform = torch.rand(row.shape, generator=generator).clamp_(1e-7, 1 - 1e-7)
            scores = posterior - (-uniform.log()).log()
        action, fallback = layout.decode(scores, beam_width=model.policy_config.flow_beam_width)
        assert not fallback
        expected_actions.append(action)
        expected_scores.append(posterior[torch.arange(len(layout.domains)),
                                          torch.tensor(layout.target(action))].sum())
    assert actual.actions == expected_actions
    torch.testing.assert_close(actual.endpoint_scores, torch.stack(expected_scores))
    assert all(torch.equal(left.get_state(), right.get_state())
               for left, right in zip(generators, reference_generators, strict=True))


def test_flow_sessions_mix_crystal_selection_and_restore_checkpoint(tmp_path: Path) -> None:
    source, choice = selection()
    crystal = crystal_step()
    model = SceneTracePolicy(replace(source.policy_config, action_mode='flow',
        vocabulary=Vocabulary.from_observations([choice.observation, crystal.observation]))).eval()
    features = model.decision_features(model.encode([[choice, crystal], [crystal, choice]]))
    model.flow_supervision(features, generator=torch.Generator().manual_seed(5)).loss.backward()
    assert torch.isfinite(model.encode_current_actions(features)).all()
    model.save_pretrained(tmp_path)
    restored = SceneTracePolicy.from_pretrained(tmp_path).eval()
    first = [PolicySession(model, seed=31), PolicySession(model, seed=47)]
    second = [PolicySession(restored, seed=31), PolicySession(restored, seed=47)]
    for expected, steps in enumerate(((choice, crystal), (crystal, choice)), 1):
        left, scores = PolicySession.act_batch(first, [step.observation for step in steps],
                                               [step.space for step in steps], sample=True)
        right, _ = PolicySession.act_batch(second[::-1], [step.observation for step in steps[::-1]],
                                            [step.space for step in steps[::-1]], sample=True)
        assert left == right[::-1]
        assert torch.isfinite(scores).all()
        for action, step in zip(left, steps, strict=True):
            step.space.command(action, revision=step.space.revision)
        assert all(session.history_length == expected for session in first)
        assert all(torch.equal(a.generator.get_state(), b.generator.get_state())
                   for a, b in zip(first, second, strict=True))


def test_failed_flow_random_draw_restores_session_transaction(monkeypatch: pytest.MonkeyPatch) -> None:
    source, step = selection()
    model = SceneTracePolicy(replace(source.policy_config, action_mode='flow')).eval()
    session = PolicySession(model, seed=19)
    reference = PolicySession(model, seed=19)
    state = session.generator.get_state()
    original = torch.multinomial
    calls = 0

    def failed_draw(input: torch.Tensor, num_samples: int, *,
                    generator: torch.Generator | None = None) -> torch.Tensor:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError('randomness source interrupted')
        return original(input, num_samples, generator=generator)

    with monkeypatch.context() as patch:
        patch.setattr(torch, 'multinomial', failed_draw)
        with pytest.raises(RuntimeError, match='source interrupted'):
            session.sample(step.observation, step.space)
    assert session.history_length == 0
    assert session.value is None
    assert torch.equal(state, session.generator.get_state())
    assert session.sample(step.observation, step.space)[0] == reference.sample(step.observation, step.space)[0]


def test_flow_endpoint_fit_decreases_with_small_shared_backbone_updates() -> None:
    source, original = selection()
    model = SceneTracePolicy(replace(source.policy_config, action_mode='flow'))
    assert original.space.selection is not None
    refs = tuple(original.space.selection.candidates)[:2]
    long = replace(original, action=('select_cards', *refs, 'finish'))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    before = None
    for _ in range(12):
        optimizer.zero_grad()
        result = model.flow_supervision(model.decision_features(model.encode([[long]])),
                                        generator=torch.Generator().manual_seed(11))
        if before is None:
            before = result.loss.detach()
        result.loss.backward()
        optimizer.step()
    assert before is not None
    assert result.loss < before * 0.8


@pytest.mark.parametrize('backend', ['sdpa', 'gdn2'])
def test_flow_mps_bf16_bounded_training_and_session(backend: str) -> None:
    if not torch.backends.mps.is_available():
        pytest.skip('MPS unavailable')
    source, choice = selection()
    crystal = crystal_step(width=11, height=11)
    model = SceneTracePolicy(replace(source.policy_config, action_mode='flow', trace_backend=backend,
        vocabulary=Vocabulary.from_observations([choice.observation, crystal.observation]))).to('mps')
    model.inference_precision = 'bf16'
    with torch.autocast('mps', dtype=torch.bfloat16):
        features = model.decision_features(model.encode([[choice, crystal]]))
        result = model.flow_supervision(features, generator=torch.Generator().manual_seed(7))
        actions = model.encode_current_actions(features)
        loss = result.loss + actions.square().mean() + features.states.square().mean()
    loss.backward()
    assert all(torch.isfinite(parameter.grad).all() for parameter in model.parameters()
               if parameter.grad is not None)
    model.eval()
    session = PolicySession(model, seed=17)
    action, score = session.sample(crystal.observation, crystal.space)
    crystal.space.command(action, revision=crystal.space.revision)
    assert session.history_length == 1
    assert torch.isfinite(score)


def test_flow_compiled_tensor_boundary_preserves_loss_and_gradients(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    compile_tensor = torch.compile

    def cpu_compile[**P](function: Callable[P, torch.Tensor], **options: object
                         ) -> Callable[P, torch.Tensor]:
        return compile_tensor(function, backend='aot_eager', fullgraph=True, dynamic=True)

    monkeypatch.setattr(torch, 'compile', cpu_compile)
    source, step = selection()
    reference = SceneTracePolicy(replace(source.policy_config, action_mode='flow'))
    compiled = SceneTracePolicy(reference.policy_config)
    compiled.load_state_dict(reference.state_dict())
    compiled.set_compilation_targets(['query_head', 'action_encoder'])
    try:
        left = reference.flow_supervision(reference.decision_features(reference.encode([[step]])),
                                           generator=torch.Generator().manual_seed(10))
        right = compiled.flow_supervision(compiled.decision_features(compiled.encode([[step]])),
                                           generator=torch.Generator().manual_seed(10))
        torch.testing.assert_close(left.loss, right.loss)
        left.loss.backward()
        right.loss.backward()
        for actual, expected in zip(compiled.parameters(), reference.parameters(), strict=True):
            torch.testing.assert_close(actual.grad, expected.grad)
        reference.eval()
        compiled.eval()
        session = PolicySession(compiled, seed=13)
        other = PolicySession(reference, seed=13)
        assert session.sample(step.observation, step.space)[0] == other.sample(step.observation, step.space)[0]
    finally:
        torch._dynamo.reset()
