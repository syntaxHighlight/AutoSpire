"""Raw-wire acceptance preserves semantics without a model observation graph."""
from copy import deepcopy

from autospire.replay_next.verification import canonical_state


def frame(refs=('a', 'b')):
    state = dict(decision='card_select', player={'hp': 20})
    return dict(**state, replay_evidence={'secret': 123}, autospire=dict(
        state=state, revision='random', legal_actions=[],
        cards=[dict(ref=r, kind=k, zone='draw', index=None, upgrade=0)
               for r, k in zip(refs, ['CARD.A', 'CARD.B'])],
        prompt={'kind': 'card_select', 'candidates': [dict(ref=refs[1], index=0)]}))


def test_session_references_and_hidden_draw_order_do_not_change_acceptance():
    first, second = frame(), frame(('other-a', 'other-b'))
    second['autospire']['cards'].reverse()
    second['autospire']['revision'] = 'other'
    second['replay_evidence']['secret'] = 999
    assert canonical_state(first) == canonical_state(second)


def test_actual_hp_and_selection_relationships_remain_part_of_acceptance():
    first = frame()
    changed = deepcopy(first)
    changed['autospire']['state']['player']['hp'] -= 1
    assert canonical_state(first) != canonical_state(changed)
    changed = deepcopy(first)
    changed['autospire']['prompt']['candidates'][0]['ref'] = 'a'
    assert canonical_state(first) != canonical_state(changed)


def test_saved_hidden_state_and_restore_protocol_are_part_of_acceptance():
    from autospire.replay_next.verification import Transcript

    def accepted(saved, epoch=1):
        before, after = frame(), frame()
        after['replay_evidence'] = dict(restored_reconstruction_checkpoint=dict(
            stage='pre_room', build_sha256='build', epoch=epoch, old_epoch=0,
            saved_projection=saved))
        trace = Transcript()
        trace.observe(dict(op='restore', name='room'), before, after,
                      dict(kind='restore', continuity=1, completed=True))
        return trace.digest

    original = dict(save_time=100, start_time=99, run_time=1, rng={'counter': 7})
    same = dict(save_time=200, start_time=199, run_time=3, rng={'counter': 7})
    changed = dict(save_time=100, start_time=99, run_time=1, rng={'counter': 8})
    assert accepted(original) == accepted(same)
    assert accepted(original) != accepted(changed)
    assert accepted(original) != accepted(original, epoch=2)
