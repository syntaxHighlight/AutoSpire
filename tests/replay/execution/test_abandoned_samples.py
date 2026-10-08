"""Discarding a combat cannot discard or publish samples from another interval."""

from pathlib import Path
from types import SimpleNamespace

import pytest

import autospire.replay.recovery.recovery_session as recovery_session

ROOT = Path(__file__).parents[3]


def arguments():
    room = dict(s=10, act=1, floor=2, kind='combat', id='ENCOUNTER')
    owner = SimpleNamespace(original_room=room, boundary_sequence=20, entry_input_sequence=9)
    return owner, dict(committed=[dict(sequence=5)], pending=[dict(sequence=12), dict(sequence=15)],
                       noncombat=[dict(sequence=9, sample_scope='noncombat')], room=room, combat_finished=False)


def test_whole_attempt_receipt_excludes_pre_entry_noncombat_and_retained_prefix():
    owner, kwargs = arguments()
    receipt = recovery_session.discarded_combat_sample_receipt(owner, **kwargs)
    assert receipt == dict(entry_room_sequence=10, boundary_sequence=20,
                           sample_sequences=[12, 15], committed_samples=0)
    assert kwargs['committed'] == [dict(sequence=5)]
    assert len(kwargs['pending']) == 2  # Validation itself never consumes labels.


@pytest.mark.parametrize('fault', ['committed', 'foreign_pending', 'noncombat_pending',
                                   'foreign_noncombat', 'finished', 'room', 'missing_sequence'])
def test_attempt_receipt_rejects_committed_or_cross_boundary_labels(fault):
    owner, kwargs = arguments()
    if fault == 'committed':
        kwargs['committed'].append(dict(sequence=12))
    elif fault == 'foreign_pending':
        kwargs['pending'].append(dict(sequence=5))
    elif fault == 'noncombat_pending':
        kwargs['pending'][0]['sample_scope'] = 'noncombat'
    elif fault == 'foreign_noncombat':
        kwargs['noncombat'].append(dict(sequence=13))
    elif fault == 'finished':
        kwargs['combat_finished'] = True
    elif fault == 'room':
        kwargs['room'] = {**kwargs['room'], 'id': 'ANOTHER'}
    else:
        kwargs['pending'].append({})
    with pytest.raises(ValueError):
        recovery_session.discarded_combat_sample_receipt(owner, **kwargs)


@pytest.mark.parametrize('sequences', [[], [12, 12, 15]])
def test_receipt_counts_labels_without_assuming_one_label_per_source_sequence(sequences):
    owner, kwargs = arguments()
    kwargs['pending'] = [dict(sequence=s) for s in sequences]
    assert recovery_session.discarded_combat_sample_receipt(owner, **kwargs)['sample_sequences'] == sequences
