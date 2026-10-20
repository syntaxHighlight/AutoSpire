"""History carries ordered selections and earlier static-map information."""

import json
from dataclasses import replace
from pathlib import Path

import torch

from encoding.tensors import Vocabulary
from game.actions import ActionSpace
from game.observation import ObservationAdapter
from policy.scene_trace import SceneTraceConfig, SceneTracePolicy, TraceStep
from tests.policy.test_complete_action_distribution import selection
from tests.policy.test_complete_actions import ordinary_target_step


def small_policy(steps: list[TraceStep]) -> SceneTracePolicy:
    torch.manual_seed(7)
    torch.set_num_threads(2)
    return SceneTracePolicy(SceneTraceConfig(
        Vocabulary.from_observations(step.observation for step in steps),
        dimension=16, heads=2, scene_layers=1, trace_layers=1, summary_tokens=2,
        trace_heads=2, scene_loops=1, trace_loops=1,
    ))


def test_order_of_same_selected_objects_can_be_learned_from_history() -> None:
    _, selected = selection()
    refs = tuple(selected.space.selection.candidates) if selected.space.selection is not None else ()
    forward = ('select_cards', refs[0], refs[1], 'finish')
    reverse = ('select_cards', refs[1], refs[0], 'finish')
    histories = [replace(selected, action=action, space=ActionSpace(str(i), {
        action: selected.space.command(action, revision=selected.space.revision)}))
        for i, action in enumerate((forward, reverse))]
    current, first, second, _, _ = ordinary_target_step()
    space = ActionSpace('later-source', {
        ('play_card', source): {'cmd': 'action', 'action': 'play_card', 'args': {'card': source}}
        for source in (first, second)})
    targets = [replace(current, space=space, action=('play_card', source))
               for source in (first, second)]
    traces = [[history, target] for history, target in zip(histories, targets, strict=True)]
    model = small_policy([*histories, *targets])
    model.scene.requires_grad_(False)
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=0.001)
    initial = model.loss(model.encode(traces)).detach()
    learned = False
    for _ in range(250):
        optimizer.zero_grad()
        loss = model.loss(model.encode(traces))
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            memory = model.encode(traces)
            scores = model.score(memory, [('play_card',)] * 2, [space] * 2)
            predicted = [options[int(logits.argmax())] for options, logits in zip(
                scores.tokens, scores.logits, strict=True)]
            if predicted == [first, second] and model.loss(memory) < initial * 0.5:
                learned = True
                break
    assert learned


def test_earlier_static_map_changes_later_scores_with_identical_current_scene() -> None:
    raw = json.loads((Path(__file__).parents[1] / 'fixtures/protocol/map.json').read_text())
    observation = ObservationAdapter(game_build='24724944', ascension=0).encode(raw['before'])
    mapped = TraceStep(observation, ActionSpace.from_response(raw['before']), tuple(raw['action']))
    node = next(entity for entity in observation.entities if entity.entity_type == 'map_node')
    changed = replace(mapped, observation=replace(observation, entities=tuple(
        replace(entity, categories={**entity.categories, 'kind': 'different-history-node'})
        if entity.ref == node.ref else entity for entity in observation.entities)))
    current, _, _, _, _ = ordinary_target_step()
    maps = {entity.ref for entity in current.observation.entities if entity.entity_type == 'map_node'}
    current = replace(current, observation=replace(
        current.observation,
        entities=tuple(entity for entity in current.observation.entities if entity.ref not in maps),
        relations=tuple(edge for edge in current.observation.relations
                        if edge.source not in maps and edge.target not in maps)))
    model = small_policy([mapped, changed, current]).eval()
    with torch.no_grad():
        memory = model.encode([[mapped, current], [changed, current]])
        torch.testing.assert_close(memory.summaries[1], memory.summaries[3])
        scores = model.score(memory, [('play_card',)] * 2, [current.space] * 2)
    assert scores.tokens[0] == scores.tokens[1]
    assert not torch.allclose(scores.logits[0, 0] - scores.logits[0, 1],
                              scores.logits[1, 0] - scores.logits[1, 1], atol=1e-7, rtol=1e-7)
