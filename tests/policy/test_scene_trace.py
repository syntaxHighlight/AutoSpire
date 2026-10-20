"""Scene/Trace behavior at the policy boundary."""

import json
from pathlib import Path

import pytest
import torch

from encoding.tensors import Vocabulary
from game.actions import ActionSpace
from game.observation import Observation, ObservationAdapter
from policy.scene_trace import SceneTraceConfig, SceneTracePolicy, TraceStep


def examples() -> tuple[list[Observation], list[ActionSpace], list[tuple[str, ...]]]:
    root = Path(__file__).parents[1] / "fixtures"
    samples = [
        json.loads((root / name).read_text())
        for name in ("protocol/card-selection.json", "protocol/card-bundles.json")
    ]
    samples += json.loads((root / "protocol/card-rewards.json").read_text())["steps"]
    samples += json.loads((root / "protocol/noncombat.json").read_text())["steps"]
    samples += json.loads((root / "protocol/reward-screen.json").read_text())["steps"]
    samples.append(json.loads((root / "protocol/map.json").read_text()))
    adapter = ObservationAdapter(game_build="24724944", ascension=0)
    observations = [adapter.encode(s["before"]) for s in samples]
    spaces = [ActionSpace.from_response(s["before"]) for s in samples]
    actions = [tuple(s["action"]) for s in samples]
    character_samples = json.loads((root / "protocol/characters.json").read_text())["characters"]
    adapter = ObservationAdapter(game_build="24724944", ascension=10)
    for sample in character_samples.values():
        observations.append(adapter.encode(sample["before"]))
        spaces.append(ActionSpace.from_response(sample["before"]))
        actions.append(tuple(sample["action"]))
    return observations, spaces, actions


def example():
    raw = json.loads((Path(__file__).parents[1] / 'fixtures/protocol/card-selection.json').read_text())
    observation = ObservationAdapter(game_build='24724944', ascension=0).encode(raw['before'])
    return TraceStep(observation, ActionSpace.from_response(raw['before']), tuple(raw['action']))


def policy(step):
    torch.manual_seed(7)
    torch.set_num_threads(2)
    return SceneTracePolicy(SceneTraceConfig(
        vocabulary=Vocabulary.from_observations([step.observation]),
        dimension=16, heads=2, scene_layers=1, trace_layers=1,
        summary_tokens=2, max_trace_tokens=512, scene_loops=1, trace_loops=1, trace_heads=2,
    ))


def test_history_policy_learns_decodes_and_roundtrips(tmp_path):
    step = example()
    model = policy(step)
    memory = model.encode([[step, step]])
    loss = model.loss(memory)
    assert torch.isfinite(loss) and loss.item() > 0
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    model.eval()
    with torch.no_grad():
        scores = model.score(memory, [()], [step.space])
        action = model.act(memory, [step.space])[0]
    step.space.command(action, revision=step.space.revision)
    model.save_pretrained(tmp_path)
    restored = SceneTracePolicy.from_pretrained(tmp_path).eval()
    with torch.no_grad():
        other = restored.score(restored.encode([[step, step]]), [()], [step.space])
    assert scores.tokens == other.tokens
    torch.testing.assert_close(scores.logits, other.logits)


def test_teacher_forcing_cannot_read_own_label_future_or_other_trajectory():
    from dataclasses import replace

    step = example()
    model = policy(step).eval()
    alternative = next(ref for ref in step.space.selection.candidates if ref != step.action[1])
    changed = replace(step, action=('select_cards', alternative, 'finish'))
    with torch.no_grad():
        baseline = model.supervise(model.encode([[step, step]]))
        future = model.supervise(model.encode([[step, changed], [changed]]))
        own = model.supervise(model.encode([[changed, step]]))
        # The card label is sub-selection 1; even its own input cannot affect this prediction.
        assert baseline.choices[1] == (0, 0, 1)
        torch.testing.assert_close(baseline.scores.logits[:2], own.scores.logits[:2])
        torch.testing.assert_close(baseline.scores.logits[:len(step.action)],
                                   future.scores.logits[:len(step.action)])
        online = model.score(model.encode([[step, step]]), [('select_cards',)], [step.space])
        row = baseline.choices.index((0, 1, 1))
        torch.testing.assert_close(baseline.scores.logits[row, :len(online.tokens[0])],
                                   online.logits[0])


def test_map_dynamics_affect_current_decision_without_repeating_static_map():
    from dataclasses import replace

    raw = json.loads((Path(__file__).parents[1] / 'fixtures/protocol/map.json').read_text())
    observation = ObservationAdapter(game_build='24724944', ascension=0).encode(raw['before'])
    step = TraceStep(observation, ActionSpace.from_response(raw['before']), tuple(raw['action']))
    model = policy(step).eval()
    from game.observation import integer
    changed = replace(step, observation=replace(observation, entities=tuple(
        replace(e, numbers={**e.numbers, 'visited': integer(1)})
        if e.entity_type == 'map_node' else e for e in observation.entities
    )))
    with torch.no_grad():
        original = model.score(model.encode([[step]]), [('select_map_node',)], [step.space])
        other = model.score(model.encode([[changed]]), [('select_map_node',)], [step.space])
    assert not torch.allclose(original.logits, other.logits, atol=1e-7, rtol=1e-7)


def test_terminal_is_observed_without_action_supervision():
    from dataclasses import replace

    step = example()
    terminal_raw = json.loads((Path(__file__).parents[1] / 'fixtures/protocol/terminal.json').read_text())
    raw = terminal_raw['state']
    terminal = TraceStep(ObservationAdapter(game_build='24724944', ascension=0).encode(raw),
                         ActionSpace.from_response(raw))
    vocab = Vocabulary.from_observations([step.observation, terminal.observation])
    model = SceneTracePolicy(replace(policy(step).policy_config, vocabulary=vocab)).eval()
    with torch.no_grad():
        first = model.supervise(model.encode([[step]]))
        second = model.supervise(model.encode([[step, terminal]]))
    assert first.action_count == second.action_count
    torch.testing.assert_close(first.loss, second.loss)


def test_map_updates_do_not_consume_static_history_capacity():
    from dataclasses import replace

    from game.observation import integer

    raw = json.loads((Path(__file__).parents[1] / 'fixtures/protocol/map.json').read_text())
    observation = ObservationAdapter(game_build='24724944', ascension=0).encode(raw['before'])
    step = TraceStep(observation, ActionSpace.from_response(raw['before']), tuple(raw['action']))
    changed = replace(step, observation=replace(observation, entities=tuple(
        replace(e, numbers={**e.numbers, 'visited': integer(1)})
        if e.entity_type == 'map_node' else e for e in observation.entities
    )))
    nodes = sum(e.entity_type == 'map_node' for e in observation.entities)
    model = SceneTracePolicy(replace(policy(step).policy_config,
                                     max_trace_tokens=nodes + 2*(2 + len(step.action))))
    assert torch.isfinite(model.loss(model.encode([[step, changed]])))


def test_legal_attached_object_remains_addressable():
    from dataclasses import replace

    from game.actions import CardSelection
    from game.observation import Entity, Relation, integer

    step = example()
    attachment = Entity('selectable-power', 'power',
                        {'kind': 'POWER.TEST', 'stack_type': 'counter', 'power_type': 'buff'},
                        {'amount': integer(1)})
    observation = replace(step.observation, entities=(*step.observation.entities, attachment),
                          relations=(*step.observation.relations,
                                     Relation(attachment.ref, 'effect_of', 'player')))
    space = ActionSpace('test', {}, CardSelection({attachment.ref: 0}, 0, 1))
    step = TraceStep(observation, space, ('select_cards', attachment.ref, 'finish'))
    model = policy(step)
    scores = model.score(model.encode([[step]]), [('select_cards',)], [space])
    assert attachment.ref in scores.tokens[0]
    assert torch.isfinite(scores.logits).all()


def test_all_existing_action_modes_train_and_decode_through_history_policy():
    observations, spaces, actions = examples()
    steps = [TraceStep(o, s, a) for o, s, a in zip(observations, spaces, actions, strict=True)]
    model = SceneTracePolicy(SceneTraceConfig(
        Vocabulary.from_observations(observations), dimension=16, heads=2,
        scene_layers=1, trace_layers=1, summary_tokens=2,
    ))
    memory = model.encode([[step] for step in steps])
    model.loss(memory).backward()
    model.eval()
    for space, action in zip(spaces, model.act(memory, spaces), strict=True):
        space.command(action, revision=space.revision)


def test_complete_action_at_resource_boundary_is_accepted():
    from dataclasses import replace

    step = example()
    space = ActionSpace('forced', {('end_turn',): {'cmd': 'action', 'action': 'end_turn', 'args': {}}})
    step = replace(step, space=space, action=('end_turn',))
    model = SceneTracePolicy(replace(policy(step).policy_config, max_action_tokens=1))
    assert model.act(model.encode([[step]]), [space]) == [('end_turn',)]


def test_summary_concatenation_and_width_adapters_preserve_scene_pointer_space() -> None:
    from dataclasses import replace

    step = example()
    config = replace(policy(step).policy_config, trace_heads=4, scene_ffn_dimension=56,
                     trace_ffn_dimension=96)
    model = SceneTracePolicy(config)
    memory = model.encode([[step]])
    assert config.trace_dimension == 32
    assert memory.summaries.shape == (1, 1, 32)
    with torch.no_grad():
        from encoding.scene_input import SceneInputAdapter

        scene = model.scene([SceneInputAdapter().encode(step.observation)])
    torch.testing.assert_close(memory.summaries[0, 0], scene.summaries[0].flatten())
    assert memory.objects[0].shape[-1] == 16
    assert memory.keys[0].shape[-1] == 32
    assert memory.maps[0].shape[-1] == model.action_head.roles.embedding_dim == 32
    assert model.action_head.score_query.in_features == 32
    assert model.action_head.score_query.out_features == 32
    assert model.trace.config.intermediate_size == 96
    assert model.scene.ffn_dimension == 56
    assert model.trace.config.num_attention_heads == 4
    torch.autograd.backward(model.loss(memory))
    assert model.scene.summary_queries.grad is not None
    assert torch.count_nonzero(model.scene.summary_queries.grad, dim=1).tolist() == [16, 16]
    assert model.action_head.objects.weight.grad is not None
    assert model.action_head.objects.weight.grad.abs().sum() > 0


@pytest.mark.parametrize('invalid', [-1, True, 1.5])
def test_invalid_explicit_ffn_dimensions_fail_at_config_boundary(invalid: object) -> None:
    from dataclasses import replace

    from game.observation import ProtocolError

    config = policy(example()).policy_config
    with pytest.raises(ProtocolError, match='FFN dimensions'):
        replace(config, scene_ffn_dimension=invalid)
