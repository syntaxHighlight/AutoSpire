"""Source traversal submits parents once, before their nested choices and receipts."""

from copy import deepcopy
from typing import Any

import pytest

from replay.compilation.budget import Budget
from replay.compilation.candidates import CompilationError
from replay.compilation.preparation import SourcePreparation
from replay.compilation.session import SourceCompiler
from replay.playback.execution import Executor


class NativeDecisions(Executor):
    """Return fixed native decisions; source interpretation and submission stay real."""

    def __init__(self, frames: list[dict[str, Any]]) -> None:
        self.records = []
        self._actions = 0
        self._automatic_actions = 0
        self._completed_combats = 0
        self.parent = None
        self.failed = False
        self.frames = deepcopy(frames)
        self.frame = self.frames.pop(0)
        for collection in ("rewards", "choices"):
            for i, item in enumerate(self.frame["autospire"].get(collection, [])):
                item.setdefault("ref", collection + str(i))

    def execute(self, instruction: dict[str, Any]) -> None:
        assert instruction['op'] == 'action'
        self.frame = self.frames.pop(0)
        for collection in ("rewards", "choices"):
            for i, item in enumerate(self.frame["autospire"].get(collection, [])):
                item.setdefault("ref", collection + str(i))
        self.parent = None
        self._actions += 1
        self._automatic_actions += instruction.get('metadata', {}).get('origin') == 'automatic'



def source(*events: dict[str, Any]) -> list[dict[str, Any]]:
    header = dict(t='header', starting_max_hp=70, starting_relics=[])
    return [dict(act=1, floor=2, s=index) | event
            for index, event in enumerate([header, dict(t='act', floor=0), *events])]


def frame(decision: str) -> dict[str, Any]:
    return dict(decision=decision, context=dict(act=1, floor=2),
                autospire=dict(schema='autospire-observation-v1',
                    action_ir_schema='autospire-action-ir-v1', revision='test',
                    legal_actions=[], cards=[], potions=[], enemies=[], rewards=[], choices=[]))


@pytest.mark.parametrize('purchase', [True, False])
def test_parent_and_nested_selection_compile_once_in_each_attempt(purchase: bool) -> None:
    card = dict(ref='native-card', kind='CARD.STRIKE', upgrade=0, zone='deck')
    grant = dict(t='relic', id='KIFUDA')
    receipt = (dict(t='buy', kind='relic', id='KIFUDA', cost_current=10, gold_on_hand=90)
               if purchase else dict(t='resolve', reward_kind='RelicReward', id='KIFUDA'))
    logs = source(grant,
                  dict(t='decision', decision_id=7, decision_type='deck_select_enchant'),
                  dict(t='pick', decision_id=7, selector='human', n_picked=1,
                       cards=[dict(c=12, id='STRIKE', up=0)]), receipt)
    initial = frame('shop' if purchase else 'reward_screen')
    if purchase:
        initial['autospire']['choices'] = [dict(index=2, kind='RELIC.KIFUDA', price=10,
            enabled=True, action='buy_relic', argument='relic_index')]
    else:
        initial['autospire']['rewards'] = [dict(index=2, kind='relic', enabled=True,
                                               model_id='RELIC.KIFUDA')]
    pending = frame('card_select')
    pending['autospire'].update(cards=[card], prompt=dict(kind='card_select', candidates=[
        dict(ref='native-card', index=0)]))
    completed = frame('shop' if purchase else 'map_select')
    completed['autospire']['cards'] = [card]
    completed['replay_evidence'] = dict(selections=[[card]])
    original = deepcopy(logs)
    preparation = SourcePreparation(logs)
    for _ in range(2):
        executor = NativeDecisions([initial, pending, completed])
        compiler = SourceCompiler(logs, executor, Budget(), preparation=preparation)
        compiler.run()
        assert [(i['action'], i['args'], i['metadata']['at']['index']) for i in compiler.instructions] == [
            ('buy_relic' if purchase else 'take_reward',
             {'relic_index' if purchase else 'reward_index': 2}, 2),
            ('select_cards', {'indices': '0'}, 4),
        ]
        assert compiler.deck == {12: 'native-card'}
        with pytest.raises(CompilationError, match='confirmed twice'):
            compiler.actions.process(logs[-1], len(logs) - 1)
        compiler.alignment.reset()
        assert not compiler.alignment.parents
    assert logs == original


def test_special_reward_receipt_does_not_submit_a_second_action() -> None:
    logs = source(dict(t='acquire', c=12, id='STRIKE', source='reward'),
                  dict(t='relic_counter', id='EGG', n=1),
                  dict(t='resolve', reward_kind='SpecialCardReward'))
    initial = frame('reward_screen')
    initial['autospire']['rewards'] = [dict(index=3, kind='special_card',
        model_id='CARD.STRIKE', enabled=True)]
    executor = NativeDecisions([initial, frame('map_select')])
    compiler = SourceCompiler(logs, executor, Budget())
    compiler.run()
    assert [(i['action'], i['args'], i['metadata']['at']['index']) for i in compiler.instructions] == [
        ('take_reward', {'reward_index': 3}, 2)]
    assert not executor.frames


def test_rest_submission_does_not_consume_its_first_card_reward_acquisition() -> None:
    logs = source(dict(t='decision', decision_id=7, decision_type='rest', options=[
        dict(option_index=0, option_id='COOK', selectable=True)]),
        dict(t='acquire', c=12, id='STRIKE', source='reward'),
        dict(t='rest', decision_id=7, option_index=0, option='COOK'))
    initial = frame('rest_site')
    initial['autospire']['choices'] = [dict(index=2, kind='COOK', enabled=True, action='choose_option'),
        dict(index=0, kind='HEAL', enabled=True, action='choose_option')]
    rewards = frame('reward_screen')
    rewards['autospire']['rewards'] = [dict(index=3, kind='card', enabled=True)]
    selection = frame('card_reward')
    selection['autospire'].update(cards=[dict(ref='reward-card', kind='CARD.STRIKE', upgrade=0)],
        prompt=dict(kind='card_reward', candidates=[dict(ref='reward-card', index=0)]))
    compiler = SourceCompiler(logs, NativeDecisions([
        initial, rewards, selection, frame('map_select')]), Budget())
    compiler.run()
    assert [(i['action'], i['args']) for i in compiler.instructions] == [
        ('choose_option', {'option_index': 2}), ('take_reward', {'reward_index': 3}),
        ('select_card_reward', {'card_index': 0}),
    ]


def test_one_relic_grant_takes_only_one_of_two_same_named_rewards() -> None:
    logs = source(dict(t='relic', id='KIFUDA'),
                  dict(t='resolve', reward_kind='RelicReward', id='KIFUDA'))
    initial = frame('reward_screen')
    initial['autospire']['rewards'] = [dict(index=index, kind='relic', enabled=True,
        model_id='RELIC.KIFUDA') for index in (0, 1)]
    remaining = deepcopy(initial)
    remaining['autospire']['rewards'].pop(0)
    compiler = SourceCompiler(logs, NativeDecisions([initial, remaining]), Budget(),
                              plan={'2:relic_reward': 0})
    compiler.run()
    assert [(i['action'], i['args']) for i in compiler.instructions] == [
        ('take_reward', {'reward_index': 0})]
    assert [r['index'] for r in compiler.executor.frame['autospire']['rewards']] == [1]


@pytest.mark.parametrize(('order', 'prompt_refs', 'picks', 'expected'), [
    ([1, 2], ['a', 'b'], [{'c': 1}], '1'),
    ([1, 2], ['a', 'b'], [{'c': 1}, {'c': 2}], '1,0'),
    ([], ['a', 'b'], [{'c': 1}], '0'),
    ([1, 2], ['a'], [{'c': 1}], '0'),
    ([1, 2], ['a', 'b'], [{'c': 1, 'option_index': 0}], '0'),
])
@pytest.mark.parametrize('evidence_kind', ['opening_draw_order', 'generated_cards'])
def test_selection_source_order_only_ranks_eligible_candidates(
        order, prompt_refs, picks, expected, evidence_kind):
    cards = [dict(ref=ref, kind='CARD.STRIKE', upgrade=0, zone='hand') for ref in ['a', 'b']]
    initial = frame('card_select')
    initial['round'] = 1
    initial['replay_evidence'] = {evidence_kind: list(reversed(cards))}
    initial['autospire'].update(cards=cards, prompt=dict(kind='card_select', candidates=[
        dict(ref=ref, index=i) for i, ref in enumerate(prompt_refs)]))
    declarations = ([dict(t='draw_order', order_c=order)]
                    if evidence_kind == 'opening_draw_order'
                    else [dict(t='generate', c=cid, id='STRIKE') for cid in order])
    logs = source(*declarations, dict(t='pick', selector='human',
        n_picked=len(picks), cards=[dict(id='STRIKE', up=0, **pick) for pick in picks]))
    completed = deepcopy(initial)
    compiler = SourceCompiler(logs, NativeDecisions([initial, completed]), Budget())
    compiler.run()
    assert [(i['action'], i['args']) for i in compiler.instructions] == [
        ('select_cards', {'indices': expected})]


def test_source_order_hint_does_not_override_an_existing_selection_binding():
    cards = [dict(ref=ref, kind='CARD.STRIKE', upgrade=0, zone='hand') for ref in ['a', 'b']]
    pending = frame('card_select')
    pending['round'] = 1
    pending['replay_evidence'] = dict(opening_draw_order=list(reversed(cards)))
    pending['autospire'].update(cards=cards, prompt=dict(kind='card_select', candidates=[
        dict(ref=ref, index=i) for i, ref in enumerate(['a', 'b'])]))
    logs = source(dict(t='draw_order', order_c=[1, 2]),
        dict(t='pick', selector='human', n_picked=1,
             cards=[dict(c=1, id='STRIKE', up=0, option_index=0)]),
        dict(t='pick', selector='human', n_picked=1, cards=[dict(c=1, id='STRIKE', up=0)]))
    compiler = SourceCompiler(logs, NativeDecisions([pending, pending, pending]), Budget())
    compiler.run()
    assert [i['args'] for i in compiler.instructions] == [{'indices': '0'}, {'indices': '0'}]
