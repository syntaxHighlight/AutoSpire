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


def test_adjacent_cache_preserves_nested_capture_restore_transcript_and_input():
    from autospire.replay_next.verification import Transcript

    first, second, restored = frame(), frame(('c', 'd')), frame(('e', 'f'))
    saved = dict(stage='pre_room', build_sha256='build', epoch=1,
                 saved_projection={'rng': {'counter': 7}})
    second['replay_evidence']['reconstruction_checkpoint'] = saved
    restored['replay_evidence']['restored_reconstruction_checkpoint'] = dict(saved, old_epoch=1, epoch=2)
    original = deepcopy([first, second, restored])
    reference, cached = Transcript(), Transcript(cache_adjacent=True)
    rows = [
        (dict(op='action', action='choose', args={}), first, second,
         dict(kind='action', parent=0, continuity=0, executed=True, completed=False)),
        (dict(op='capture', name='save', mode='room'), second, second,
         dict(kind='capture', continuity=0)),
        (dict(op='restore', name='save'), second, restored,
         dict(kind='restore', continuity=1, completed=True)),
        (dict(op='action', action='select', args={}), restored, first,
         dict(kind='action', parent=None, continuity=1, executed=True, completed=True)),
    ]
    for row in rows:
        reference.observe(*row)
        cached.observe(*row)
        assert cached.positions == reference.positions
    assert [first, second, restored] == original
    independent = Transcript(cache_adjacent=True)
    independent.observe(*rows[0])
    assert independent.digest == reference.positions[0]


def test_adjacent_encoding_preserves_frozen_json_digests() -> None:
    from autospire.replay_next.verification import Transcript

    first, second = frame(), frame(('c', 'd'))
    first['autospire']['state']['player'].update(
        label='中文\\"\n😀', amount=-0.0, scale=1e-20, values=[True, None, 3.5])
    second['autospire']['state']['player'].update(label='é', amount=10.0)
    trace = Transcript(cache_adjacent=True, collect_steps=True)
    command = dict(op='action', action='select_cards', args={'indices': '0'})
    receipt = dict(kind='action', parent=None, continuity=0, executed=True, completed=True)
    trace.observe(command, first, second, receipt)
    trace.observe(command, second, first, receipt)
    # Produced by the frozen pre-optimization Transcript, not the new encoder.
    assert trace.positions == [
        'f102d17acb78be65a26d12706ad393d52228291ceec80cab8145d1d84b4e9e87',
        'f6ffa79773f8e683f5142a83bbdf90cf34f174b924a39e6e35ecac192983a3ac',
    ]
    assert trace.steps == [
        '70b3a1f551b0a487ad405c41ad9324ba7c448998718c5647fb00ca02e41e8975',
        'c8afade7f2957f717d066cd10a009148fd3c13e23b583afc36ff01e9768edc66',
    ]
