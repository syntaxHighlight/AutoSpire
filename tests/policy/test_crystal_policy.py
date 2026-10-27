"""Crystal decisions through the public policy lifecycle."""
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

import pytest
import torch

from encoding.tensors import Vocabulary
from game.actions import ActionSpace
from game.observation import Entity, Number, Relation
from policy.scene_trace import SceneTraceConfig, SceneTracePolicy, TraceStep
from tests.policy.test_scene_trace import example


def crystal_step(*, width: int = 3, height: int = 2) -> TraceStep:
    base = example()
    entities = [entity for entity in base.observation.entities
                if entity.entity_type in ('context', 'player', 'potion')]
    entities = [replace(entity, categories={**entity.categories, 'phase': 'event_choice'})
                if entity.entity_type == 'context' else entity for entity in entities]
    if not any(entity.entity_type == 'potion' for entity in entities):
        entities.append(Entity('potion-0', 'potion', {'kind': 'POTION.FIRE_POTION',
                        'target_type': 'AnyEnemy', 'usage': 'Combat'}, {'position': Number(0)}))
    relations: list[Relation] = []
    commands: dict[tuple[str, ...], dict[str, object]] = {}
    for y in range(height):
        for x in range(width):
            for tool in ('small', 'big'):
                ref = f'cell-{tool}-{x}-{y}'
                entities.append(Entity(ref, 'choice', {
                    'kind': f'crystal_sphere_{tool}', 'action': 'choose_option',
                    'context': 'EVENT.CRYSTAL_SPHERE:minigame',
                }, {'enabled': Number(int((x, y) != (0, 0))), 'price': Number(0)}))
                fields = dict(grid_x=x, grid_y=y, grid_width=width, grid_height=height,
                              divinations_remaining=2, hidden=int((x, y) != (0, 0)))
                for name, value in fields.items():
                    attr = f'{ref}:{name}'
                    entities.append(Entity(attr, 'attribute', {'kind': name, 'source': 'visible'},
                                           {'amount': Number(Decimal(value))}))
                    relations.append(Relation(attr, 'attribute_of', ref))
                if (x, y) != (0, 0):
                    commands['choose_option', ref] = {'cmd': 'choose_option', 'option_index': len(commands)}
    for entity in entities:
        if entity.entity_type == 'potion':
            commands['discard_potion', entity.ref] = {'cmd': 'discard_potion', 'potion_index': 0}
    observation = replace(base.observation, entities=tuple(entities), relations=tuple(relations))
    space = ActionSpace('crystal-test', commands)
    return TraceStep(observation, space, next(iter(commands)))


def model_for(step: TraceStep, *, channels: int = 4) -> SceneTracePolicy:
    torch.manual_seed(42)
    torch.set_num_threads(2)
    return SceneTracePolicy(SceneTraceConfig(
        Vocabulary.from_observations([step.observation]), dimension=16, heads=2,
        scene_layers=1, trace_layers=1, scene_loops=1, trace_loops=1,
        trace_heads=2, summary_tokens=2, crystal_channels=channels,
    )).eval()


def test_crystal_channels_enter_shared_scene_and_preserve_joint_probabilities() -> None:
    step = crystal_step()
    model = model_for(step)
    scene_inputs: list[torch.Tensor] = []
    hook = model.scene.interaction.layers[0].register_forward_pre_hook(
        lambda _module, inputs: scene_inputs.append(inputs[0].detach()))
    memory = model.encode([[step]])
    hook.remove()
    layout = memory.crystals[0]
    assert layout is not None
    assert scene_inputs[0].shape == (
        1, model.scene.summary_queries.shape[0] + layout.interaction_count(4),
        model.scene.dimension,
    )
    assert memory.summaries.shape == (1, 1, model.policy_config.trace_dimension)
    scores = model.score(memory, [('choose_option',)], [step.space])
    assert set(scores.tokens[0]) == set(step.space.options(('choose_option',)))
    for _ in range(4):
        actions, probability = model.sample(memory, [step.space], use_cache=False)
        step.space.command(actions[0], revision=step.space.revision)
        torch.testing.assert_close(probability, model.log_prob(memory, actions))
    supervision = model.supervise(memory)
    torch.testing.assert_close(supervision.loss, -model.log_prob(memory, [step.action])[0])
    supervision.loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert model.scene.interaction.layers[0].self_attn.in_proj_weight.grad is not None
    assert model.crystal_encoder.spatial[0].weight.grad is not None
    assert model.crystal_encoder.channel_identity.grad is not None
    assert model.scene.summary_queries.grad is not None


def test_crystal_revealed_cells_and_label_independence(tmp_path: Path) -> None:
    step = crystal_step()
    model = model_for(step)
    other = replace(step, action=list(step.space.commands)[-1])
    left = model.encode([[step]])
    right = model.encode([[other]])
    torch.testing.assert_close(left.summaries, right.summaries)
    changed = replace(step, observation=replace(step.observation, entities=tuple(
        replace(entity, numbers={'amount': Number(Decimal(1))})
        if entity.ref in ('cell-small-0-0:hidden', 'cell-big-0-0:hidden') else entity
        for entity in step.observation.entities)))
    assert not torch.allclose(left.summaries, model.encode([[changed]]).summaries)
    model.save_pretrained(tmp_path)
    restored = SceneTracePolicy.from_pretrained(tmp_path)
    torch.testing.assert_close(model.log_prob(left, [step.action]),
                               restored.log_prob(restored.encode([[step]]), [step.action]))


def test_crystal_accuracy_matches_deployed_greedy_when_joint_maximum_differs() -> None:
    from policy.inference_decode import _crystal_actions

    step = crystal_step()
    model = model_for(step)
    layout = model.encode([[step]]).crystals[0]
    assert layout is not None
    generator = torch.Generator().manual_seed(123)
    queries = [torch.randn(model.policy_config.trace_dimension, generator=generator) * 3
               for _ in range(4)]
    query = queries[3].requires_grad_()
    head = model.crystal_head
    greedy, _ = head.decode(query, layout, sample=False)
    references = tuple(layout.clicks)
    joint_best = references[int(head.scores(query, layout, references).argmax())]
    assert greedy != joint_best
    deployed, _ = _crystal_actions(head, query[None], [layout],
                                   sample=False, generators=[None])
    assert deployed == [greedy]
    for reference in (greedy, joint_best):
        log_probability, correct = head.selected_statistics(query, layout, reference)
        assert bool(correct) == (reference == greedy)
        expected = head.log_prob(query, layout, reference)
        torch.testing.assert_close(log_probability, expected)
        torch.testing.assert_close(torch.autograd.grad(log_probability, query)[0],
                                   torch.autograd.grad(expected, query)[0])


def test_crystal_reads_small_public_fields_without_duplicate_validation() -> None:
    step = crystal_step()
    changed = replace(step, observation=replace(step.observation, entities=tuple(
        replace(entity, numbers={'amount': Number(Decimal(7))})
        if entity.ref == 'cell-big-0-0:divinations_remaining' else entity
        for entity in step.observation.entities)))
    model = model_for(step)
    torch.testing.assert_close(model.encode([[step]]).summaries,
                               model.encode([[changed]]).summaries)


def test_crystal_mixed_history_slots_and_ordinary_resume() -> None:
    step = crystal_step()
    ordinary = example()
    model = SceneTracePolicy(replace(model_for(step).policy_config,
        vocabulary=Vocabulary.from_observations([step.observation, ordinary.observation])))
    model.set_activation_checkpointing(True)
    memory = model.encode([[step, ordinary], [ordinary, step]])
    result = model.supervise(memory)
    assert result.action_count == 4
    result.loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert [len(row.values) for row in model.predict_values(memory)] == [2, 2]


def test_native_crystal_model_clicks_and_reward_resume() -> None:
    import os

    import pytest

    from game.engine import EngineClient
    from game.observation import ObservationAdapter
    from tests.game.engine.test_crystal_sphere import finish_rewards, start_sphere, visible_choice

    if not os.environ.get('AUTOSPIRE_ENGINE'):
        pytest.skip('local engine not configured')
    adapter = ObservationAdapter(game_build='24724944', ascension=0)
    with EngineClient(Path(os.environ['AUTOSPIRE_ENGINE']), allow_debug=True) as client:
        state = start_sphere(client, 'model-input-compute', 'UNCOVER_FUTURE')
        for tool in ('crystal_sphere_small', 'crystal_sphere_big', 'crystal_sphere_big'):
            space = ActionSpace.from_response(state)
            observation = adapter.encode(state)
            step = TraceStep(observation, space)
            model = model_for(step)
            memory = model.encode([[step]])
            choices = model.score(memory, [('choose_option',)], [space])
            refs = {choice['ref'] for choice in state['autospire']['choices'] if choice['kind'] == tool}
            candidates = [i for i, ref in enumerate(choices.tokens[0]) if ref in refs]
            index = max(candidates, key=lambda i: float(choices.logits[0, i].detach()))
            action = ('choose_option', choices.tokens[0][index])
            assert torch.isfinite(model.log_prob(memory, [action])).all()
            state = client.submit(action, revision=space.revision)
        for _ in range(6):
            if state.get('minigame') != 'crystal_sphere':
                break
            choice = visible_choice(state)
            state = client.submit(('choose_option', choice['ref']),
                                  revision=ActionSpace.from_response(state).revision)
        state, _ = finish_rewards(client, state)
        assert state['decision'] == 'map_select'


def test_crystal_discard_probability_and_history() -> None:
    step = crystal_step()
    action = next(action for action in step.space.commands if action[0] == 'discard_potion')
    step = replace(step, action=action)
    model = model_for(step)
    memory = model.encode([[step]])
    result = model.supervise(memory)
    torch.testing.assert_close(result.loss, -model.log_prob(memory, [action])[0])
    assert result.action_count == 1
    assert model.predict_values(memory)[0].values.shape[0] == 1


def test_crystal_lazy_scores_preserve_supervision_autocast() -> None:
    step = crystal_step()
    model = model_for(step)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        memory = model.encode([[step]])
        result = model.supervise(memory)
        expected = model.score(memory, [('choose_option',)], [step.space])
    actual = result.scores
    row = actual.tokens.index(expected.tokens[0])
    torch.testing.assert_close(actual.logits[row, :len(expected.tokens[0])], expected.logits[0])


def test_crystal_record_order_does_not_choose_a_different_tool_representation() -> None:
    step = crystal_step()
    reordered = replace(step, observation=replace(step.observation,
                        entities=tuple(reversed(step.observation.entities)),
                        relations=tuple(reversed(step.observation.relations))))
    model = model_for(step)
    left, right = model.encode([[step]]), model.encode([[reordered]])
    torch.testing.assert_close(left.summaries, right.summaries)
    torch.testing.assert_close(model.log_prob(left, [step.action]),
                               model.log_prob(right, [step.action]))


def test_crystal_coordinate_probabilities_use_bounded_physical_capacities() -> None:
    step = crystal_step()
    model = model_for(step)
    memory = model.encode([[step]])
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],
                                record_shapes=True) as profile:
        result = model.supervise(memory)
    widths = [event.input_shapes[0][0] for event in profile.events()
              if event.name == 'aten::scatter' and len(event.input_shapes[0]) == 1]
    assert widths and all(width & (width - 1) == 0 for width in widths)
    torch.testing.assert_close(result.loss, -model.log_prob(memory, [step.action])[0])


def test_crystal_channel_identity_and_configuration(tmp_path: Path) -> None:
    step = crystal_step()
    model = model_for(step, channels=3)
    seen: list[torch.Tensor] = []
    interaction_hook = model.scene.interaction.layers[0].register_forward_pre_hook(
        lambda _module, inputs: seen.append(inputs[0].detach()))
    memory = model.encode([[step]])
    interaction_hook.remove()
    layout = memory.crystals[0]
    assert layout is not None
    assert seen[0].shape[1] == 2 + layout.interaction_count(3)
    channels = seen[0][0, 2:5]
    assert not torch.allclose(channels[0], channels[1])
    model.save_pretrained(tmp_path)
    restored = SceneTracePolicy.from_pretrained(tmp_path)
    assert restored.policy_config.crystal_channels == 3
    torch.testing.assert_close(memory.summaries, restored.encode([[step]]).summaries)


@pytest.mark.parametrize('precision', ['fp32', 'bf16'])
def test_crystal_eleven_by_eleven_mps_checkpoint_backward(precision: str) -> None:
    if not torch.backends.mps.is_available():
        pytest.skip('MPS unavailable')
    step = crystal_step(width=11, height=11)
    model = model_for(step).to('mps').train()
    model.set_activation_checkpointing(True)
    with torch.autocast('mps', dtype=torch.bfloat16, enabled=precision == 'bf16'):
        memory = model.encode([[step]])
        result = model.supervise(memory)
    result.loss.backward()
    assert torch.isfinite(result.loss)
    for parameter in (model.crystal_encoder.spatial[0].weight,
                      model.crystal_encoder.channel_identity,
                      model.scene.interaction.layers[0].self_attn.in_proj_weight):
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()


def test_crystal_channels_follow_scene_resource_limit() -> None:
    from game.observation import ProtocolError

    step = crystal_step()
    config = replace(model_for(step).policy_config, max_entities=1)
    with pytest.raises(ProtocolError, match='entity resource limit'):
        SceneTracePolicy(config).encode([[step]])


def test_crystal_channels_support_independent_field_width() -> None:
    step = crystal_step()
    config = replace(model_for(step).policy_config, field_dimension=8)
    model = SceneTracePolicy(config)
    memory = model.encode([[step]])
    assert memory.summaries.shape[-1] == config.trace_dimension
    model.supervise(memory).loss.backward()
    assert model.crystal_encoder.channel_projection.weight.grad is not None
    assert model.scene.main_projection.weight.grad is not None


def test_crystal_whole_board_channels_flatten_with_shared_spatial_projection() -> None:
    from policy.crystal import BOARD_SIZE

    step = crystal_step(width=11, height=11)
    model = model_for(step)
    convolution: list[torch.Tensor] = []
    scene_inputs: list[torch.Tensor] = []
    convolution_hook = model.crystal_encoder.spatial.register_forward_hook(
        lambda _module, _args, output: convolution.append(output.detach()))
    interaction_hook = model.scene.interaction.layers[0].register_forward_pre_hook(
        lambda _module, inputs: scene_inputs.append(inputs[0].detach()))
    memory = model.encode([[step]])
    convolution_hook.remove()
    interaction_hook.remove()
    assert convolution[0].shape == (1, 4, BOARD_SIZE, BOARD_SIZE)
    assert model.crystal_encoder.spatial[0].in_channels == model.scene.field_dimension
    assert model.crystal_encoder.spatial[2].in_channels == 4
    assert model.crystal_encoder.channel_projection.in_features == BOARD_SIZE ** 2
    expected = (model.crystal_encoder.channel_projection(convolution[0].flatten(2))
                + model.crystal_encoder.channel_identity)
    torch.testing.assert_close(scene_inputs[0][:, 2:6], expected)
    assert memory.summaries.shape == (1, 1, model.policy_config.trace_dimension)


def test_crystal_confident_tool_distribution_retains_target_gradient() -> None:
    from policy.crystal import CrystalHead

    head = CrystalHead(1)
    with torch.no_grad():
        head.tools.weight.copy_(torch.tensor([[9.], [-9.]]))
        head.roles.weight.zero_()
        head.key.weight.fill_(1.)
    query = torch.ones((2, 1), requires_grad=True)
    probabilities, _ = head.distribution_batch(query, torch.tensor([[0, 1], [0, 1]]),
                                               torch.tensor([[True, True], [True, False]]), 0)
    assert probabilities[0, 0] < 0
    assert probabilities[1, 0] == 0
    gradient, = torch.autograd.grad(-probabilities[:, 0].sum(), head.tools.weight)
    assert gradient[0, 0] < 0
    assert gradient.sum().abs() < 1e-13
    torch.testing.assert_close(gradient[:, 0], torch.tensor([-1.5229979e-8, 1.5229979e-8]),
                               rtol=2e-6, atol=0)


@pytest.mark.parametrize('device', ['cpu', 'mps'])
def test_crystal_inductor_inference_handles_dynamic_singleton_rows(device: str) -> None:
    from policy.crystal import CrystalHead

    if device == 'mps' and not torch.backends.mps.is_available():
        pytest.skip('MPS unavailable')
    torch._dynamo.reset()
    head = CrystalHead(4).to(device).eval()
    query = torch.ones((1, 4), device=device)
    rows = [(torch.arange(width, device=device)[None],
             torch.arange(width, device=device)[None] < count)
            for width, count in ((2, 1), (4, 3), (1, 1))]
    with torch.inference_mode():
        expected = [head.distribution_batch(query, values, valid, 1)[0] for values, valid in rows]
        head.set_inference_compilation(True)
        for (values, valid), reference in zip(rows, expected, strict=True):
            actual, _ = head.distribution_batch(query, values, valid, 1)
            torch.testing.assert_close(actual, reference, rtol=2e-5, atol=2e-6)
