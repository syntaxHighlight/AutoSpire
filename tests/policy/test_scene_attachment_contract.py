"""Attachment behavior through the public Scene/Trace policy boundary."""

from dataclasses import replace

import pytest
import torch

from game.actions import ActionSpace, CardSelection
from game.observation import Entity, ProtocolError, Relation, integer
from policy.scene_trace import TraceStep
from tests.policy.test_scene_trace import example, policy


def test_policy_rejects_direct_attachment_selection() -> None:
    step = example()
    effect = Entity('unsupported-power', 'power',
                    {'kind': 'POWER.TEST', 'stack_type': 'counter', 'power_type': 'buff'},
                    {'amount': integer(1)})
    observation = replace(step.observation, entities=(*step.observation.entities, effect),
                          relations=(*step.observation.relations,
                                     Relation(effect.ref, 'effect_of', 'player')))
    space = ActionSpace('test', {}, CardSelection({effect.ref: 0}, 0, 1))
    selected = TraceStep(observation, space, ('select_cards', effect.ref, 'finish'))
    with pytest.raises(ProtocolError, match='attachment'):
        policy(selected).encode([[selected]])


def test_owned_by_does_not_change_policy_scores() -> None:
    step = example()
    changed = replace(step, observation=replace(step.observation, relations=tuple(
        edge for edge in step.observation.relations if edge.kind != 'owned_by')))
    model = policy(step).eval()
    with torch.no_grad():
        before = model.score(model.encode([[step]]), [('select_cards',)], [step.space])
        after = model.score(model.encode([[changed]]), [('select_cards',)], [step.space])
    assert before.tokens == after.tokens
    torch.testing.assert_close(before.logits, after.logits)


def nested_step() -> TraceStep:
    step = example()
    cards = [entity for entity in step.observation.entities if entity.entity_type == 'card']
    enemy = Entity('attachment-enemy', 'enemy', {'kind': 'MONSTER.TEST'},
                   {field: integer(value) for field, value in
                    (('hp', 20), ('max_hp', 20), ('block', 0), ('position', 0))})
    additions = (
        enemy,
        Entity('nested-power', 'power',
               {'kind': 'POWER.TEST', 'stack_type': 'counter', 'power_type': 'buff'},
               {'amount': integer(2)}),
        Entity('nested-effect', 'card_effect',
               {'kind': 'ENCHANTMENT.TEST', 'effect_type': 'enchantment'},
               {'amount': integer(3)}),
        Entity('nested-intent', 'intent', {'kind': 'attack'},
               {'damage': integer(7), 'hits': integer(2)}),
        Entity('nested-attribute', 'attribute', {'kind': 'damage', 'source': 'instance'},
               {'amount': integer(11)}),
    )
    return replace(step, observation=replace(
        step.observation, entities=(*step.observation.entities, *additions),
        relations=(*step.observation.relations,
                   Relation('nested-power', 'effect_of', 'player'),
                   Relation('nested-effect', 'effect_of', cards[0].ref),
                   Relation('nested-intent', 'intent_of', enemy.ref),
                   Relation('nested-attribute', 'attribute_of', 'nested-power'))))


def test_nested_attachment_inputs_train_without_becoming_action_objects() -> None:
    step = nested_step()
    model = policy(step)
    memory = model.encode([[step]])
    assert not {'nested-power', 'nested-effect', 'nested-intent',
                'nested-attribute'}.intersection(memory.references[0])
    model.loss(memory).backward()
    parameters = dict(model.named_parameters())
    for kind in ('attribute', 'power', 'card_effect', 'intent'):
        gradient = parameters[f'scene.fields.projections.{kind}.weight'].grad
        assert gradient is not None and gradient.abs().sum() > 0
        assert torch.isfinite(gradient).all()
    changed = replace(step, observation=replace(step.observation, entities=tuple(
        replace(entity, numbers={'amount': integer(99)})
        if entity.ref == 'nested-attribute' else entity for entity in step.observation.entities)))
    with torch.no_grad():
        before = model.score(model.encode([[step]]), [('select_cards',)], [step.space])
        after = model.score(model.encode([[changed]]), [('select_cards',)], [step.space])
    assert not torch.equal(before.logits, after.logits)


def test_attachment_order_and_reference_names_do_not_change_policy_scores() -> None:
    step = nested_step()
    # Preserve subject references used by the legal action space, and rename
    # every internal attachment to a different opaque transport identifier.
    refs = {entity.ref: f'opaque-{index}' if entity.entity_type in
            {'attribute', 'power', 'card_effect', 'intent'} else entity.ref
            for index, entity in enumerate(step.observation.entities)}
    changed = replace(step, observation=replace(
        step.observation,
        entities=tuple(replace(entity, ref=refs[entity.ref])
                       for entity in reversed(step.observation.entities)),
        relations=tuple(replace(edge, source=refs[edge.source], target=refs[edge.target])
                        for edge in reversed(step.observation.relations))))
    model = policy(step).eval()
    with torch.no_grad():
        before = model.score(model.encode([[step]]), [('select_cards',)], [step.space])
        after = model.score(model.encode([[changed]]), [('select_cards',)], [step.space])
    assert before.tokens == after.tokens
    torch.testing.assert_close(before.logits, after.logits, rtol=3e-5, atol=3e-6)


def test_policy_observes_block_status_without_header_positions() -> None:
    from encoding.scene_input import BlockStatus, SceneInputAdapter

    step = example()
    scene = SceneInputAdapter().encode(step.observation)
    model = policy(step).eval()
    outputs = []
    for status in (BlockStatus.EMPTY, BlockStatus.UNKNOWN, BlockStatus.NOT_APPLICABLE,
                   BlockStatus.NO_UPDATE):
        altered = replace(step, scene=replace(scene, map_block=replace(scene.map_block, status=status)))
        with torch.no_grad():
            scores = model.score(model.encode([[altered]]), [('select_cards',)], [step.space])
        outputs.append(scores.logits)
    assert all(not torch.allclose(left, right) for index, left in enumerate(outputs)
               for right in outputs[index + 1:])


def test_policy_can_fit_card_choices_conditioned_on_internal_effect() -> None:
    from encoding.tensors import Vocabulary
    from policy.scene_trace import SceneTracePolicy

    source = example()
    cards = list(source.space.selection.candidates)[:2]
    space = ActionSpace('fit-effects', {}, CardSelection(dict(zip(cards, (0, 1))), 1, 1))
    steps = []
    for amount, selected in zip((0, 1000), cards, strict=True):
        effect = Entity('fit-effect', 'card_effect',
                        {'kind': 'ENCHANTMENT.TEST', 'effect_type': 'enchantment'},
                        {'amount': integer(amount)})
        steps.append(TraceStep(replace(
            source.observation, entities=(*source.observation.entities, effect),
            relations=(*source.observation.relations,
                       Relation(effect.ref, 'effect_of', cards[0]))),
            space, ('select_cards', selected, 'finish')))
    model = SceneTracePolicy(replace(policy(steps[0]).policy_config,
                                    vocabulary=Vocabulary.from_observations(
                                        [step.observation for step in steps])))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    first_loss = float(model.loss(model.encode([[step] for step in steps])).detach())
    for _ in range(80):
        optimizer.zero_grad()
        loss = model.loss(model.encode([[step] for step in steps]))
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        memory = model.encode([[step] for step in steps])
        final_loss = float(model.loss(memory))
        actions = model.act(memory, [space, space])
    assert final_loss < first_loss * 0.2
    assert actions == [step.action for step in steps]


@pytest.mark.parametrize('malformation', ['cross-link', 'owner-type'])
def test_policy_rejects_unsupported_attachment_graphs(malformation: str) -> None:
    step = nested_step()
    if malformation == 'cross-link':
        edges = (*step.observation.relations,
                 Relation('nested-attribute', 'candidate_for', 'context'))
    else:
        card = next(entity.ref for entity in step.observation.entities if entity.entity_type == 'card')
        edges = tuple(replace(edge, target=card) if edge.source == 'nested-power' else edge
                      for edge in step.observation.relations)
    invalid = replace(step, observation=replace(step.observation, relations=edges))
    with pytest.raises(ProtocolError, match='attachment'):
        policy(invalid).encode([[invalid]])
