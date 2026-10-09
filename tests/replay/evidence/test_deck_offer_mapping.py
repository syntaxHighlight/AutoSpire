"""Source offer positions may differ from native selector positions."""

from copy import deepcopy

import pytest

from autospire.replay.evidence.source_cards import deck_pick_indices


def fixture():
    cards = [dict(ref=ref, kind='CARD.' + kind, upgrade=up, zone='deck')
             for ref, kind, up in [('a', 'STRIKE', 0), ('b', 'STRIKE', 0),
                                   ('c', 'DEFEND', 1), ('d', 'ASCENDERS_BANE', 0)]]
    options = [dict(option_index=i, option_id=card['kind'].split('.', 1)[1], up=card['upgrade'],
                    instance_id=cid, presented=True, selectable=cid != 40)
               for i, (cid, card) in enumerate([(30, cards[2]), (10, cards[0]),
                                                (40, cards[3]), (20, cards[1])])]
    offer = dict(decision_id=1, decision_type='deck_select_enchant', n_presented=4,
                 n_selectable=3, min_select=1, max_select=1, options=options)
    pick = dict(decision_id=1, decision_type='deck_select_enchant', n_picked=1,
                cards=[dict(option_index=3, c=20, id='STRIKE', up=0)])
    return pick, offer, {'a': 0, 'b': 1, 'c': 2}, cards, {10: 'a', 20: 'b', 30: 'c', 40: 'd'}


def test_shuffled_offer_uses_proven_identity_including_duplicate_and_disabled_cards():
    pick, offer, candidates, cards, bindings = fixture()
    original = deepcopy((pick, offer, candidates, cards, bindings))
    assert deck_pick_indices(pick, offer, candidates, cards, bindings=bindings) == [1]
    assert (pick, offer, candidates, cards, bindings) == original
    with pytest.raises(ValueError, match='deck selection offer mismatch'):
        deck_pick_indices(pick, offer, candidates, cards)


def test_offer_array_order_does_not_replace_declared_option_indices():
    pick, offer, candidates, cards, bindings = fixture()
    offer['options'].reverse()
    assert deck_pick_indices(pick, offer, candidates, cards, bindings=bindings) == [1]


@pytest.mark.parametrize('fault', ['missing_cid', 'empty_mapping', 'alias', 'non_deck',
                                  'unpicked_kind', 'unpicked_upgrade', 'disabled_metadata',
                                  'availability', 'picked_identity'])
def test_identity_mapping_still_validates_every_offer_and_selected_identity(fault):
    pick, offer, candidates, cards, bindings = fixture()
    if fault == 'missing_cid':
        del bindings[30]
    elif fault == 'empty_mapping':
        bindings = {}
    elif fault == 'alias':
        bindings[10] = bindings[20]
    elif fault == 'non_deck':
        cards[2]['zone'] = 'hand'
    elif fault == 'unpicked_kind':
        offer['options'][0]['option_id'] = 'BASH'
    elif fault == 'unpicked_upgrade':
        offer['options'][0]['up'] = 0
    elif fault == 'disabled_metadata':
        offer['options'][2]['option_id'] = 'STRIKE'
    elif fault == 'availability':
        offer['options'][2]['selectable'] = True
    elif fault == 'picked_identity':
        pick['cards'][0]['c'] = 10
    with pytest.raises(ValueError):
        deck_pick_indices(pick, offer, candidates, cards, bindings=bindings)
