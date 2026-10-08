"""Source identities consume frozen native completions, independent of pile rules."""
import json
from copy import deepcopy
from pathlib import Path

import pytest

from autospire.replay.evidence.turn_end_cards import TurnEndCardTimeline
from tests.replay.evidence.turn_end_fixture_evidence import synthetic_completion


def fixture():
    # Only identities are taken from the immutable old capture. The v4 journal
    # below is an explicit mock, never a claim that the old capture proves v4.
    raw = json.loads((Path(__file__).parents[2] / 'fixtures/replay/turn-end-card-transfers.json').read_text())
    originals, flush = raw['turn_end_card_events'], deepcopy(raw['actual_flush'])
    first = originals[0]
    ledger = TurnEndCardTimeline(**{key: first[key] for key in (
        'combat_ref', 'player_ref', 'player_kind', 'pcs_ref', 'act', 'floor', 'act_floor')})
    rows = []
    for original in (originals[0], originals[5]):
        entry = deepcopy(original)
        entry.update(cursor=len(rows), caused_by_ethereal=None, cancellation_reason=None, native_is_ending=None)
        rows.append(entry)
        # Deliberately variable diagnostic stages, not the former five stages.
        diagnostic = deepcopy(entry)
        diagnostic.update(cursor=len(rows), stage='native_callback_observed')
        rows.append(diagnostic)
        rows.append(synthetic_completion(entry, cursor=len(rows)))
    flush['turn_end_card_cursor'] = len(rows)
    evidence = dict(turn_end_card_history_version=4, pending_turn_end_cards=[],
                    turn_end_card_combat_ref=first['combat_ref'], creature_combat_ref=first['combat_ref'],
                    turn_end_card_player_ref=first['player_ref'], energy_player_ref=first['player_ref'],
                    turn_end_card_events=rows)
    refs = {80: originals[0]['card_ref'], 81: originals[5]['card_ref'], 82: flush['flushed'][0]['ref']}
    cards = {r['card_ref']: dict(kind=r['card_kind'], upgrade=r['upgrade'], zone='hand') for r in rows}
    cards[refs[82]] = dict(kind='CARD.BASH', upgrade=0, zone='hand')
    args = dict(source_round=4, previous_hand=[80, 81, 82], card_refs=refs, before_cards=cards)
    return ledger, evidence, flush, args


def test_completion_removes_source_hand_without_consulting_final_piles():
    ledger, evidence, flush, args = fixture()
    ledger.observe(evidence)
    with pytest.raises(ValueError, match='unconsumed'):
        ledger.require_idle()
    hand, proofs = ledger.consume_flush(flush, **args)
    assert hand == [82] and [p.card_id for p in proofs] == [80, 81]
    assert [p.last_cursor for p in proofs] == [2, 5]
    ledger.require_idle()
    assert args['previous_hand'] == [80, 81, 82]


def test_native_disposition_is_authoritative_without_python_pile_rules():
    ledger, evidence, flush, args = fixture()
    evidence['turn_end_card_events'][2].update(target_pile='Exhaust', caused_by_ethereal=True)
    # Raw diagnostics are deliberately different; the engine owns their proof.
    evidence['turn_end_card_events'][1].update(position='Top', skip_visuals=False, destination='Unknown')
    ledger.observe(evidence)
    _, proofs = ledger.consume_flush(flush, **args)
    assert proofs[0].target_pile == 'Exhaust' and proofs[0].caused_by_ethereal is True


@pytest.mark.parametrize('version', [None, True, 1, 2, 3, 5])
def test_old_or_untyped_capability_is_never_upgraded(version):
    ledger, evidence, _, _ = fixture()
    evidence['turn_end_card_history_version'] = version
    with pytest.raises(ValueError, match='unsupported capability'):
        ledger.observe(evidence)


@pytest.mark.parametrize('index,key,value', [
    (0, 'cursor', True), (0, 'combat_ref', 'foreign'), (0, 'pcs_ref', 'foreign'),
    (0, 'player_kind', 'CHARACTER.SILENT'), (0, 'floor', 99), (0, 'round', True),
    (0, 'ordinal', True), (0, 'operation_id', True), (0, 'card_owner_ref', 'foreign'),
    (0, 'card_ref', 'foreign'), (0, 'card_kind', 'CARD.BURN'), (0, 'upgrade', True),
    (1, 'upgrade', False), (0, 'error', 'fault'), (2, 'first_cursor', True),
    (2, 'first_cursor', 1), (2, 'first_cursor', -1), (2, 'target_pile', None),
    (2, 'caused_by_ethereal', None), (2, 'caused_by_ethereal', 1),
    (2, 'disposition', 'unknown'), (2, 'play_cancelled', True), (2, 'play_cancelled', 0),
    (2, 'stage', 'native_callback_observed'), (3, 'operation_id', 1), (3, 'ordinal', 0),
    (3, 'round', 5),
])
def test_bad_completion_or_identity_never_advances_cursor(index, key, value):
    ledger, evidence, flush, args = fixture()
    evidence['turn_end_card_events'][index][key] = value
    with pytest.raises(ValueError):
        ledger.observe(evidence)
        ledger.consume_flush(flush, **args)
    assert ledger.cursor == 0


@pytest.mark.parametrize('end', [None, True, -1, 7, 1, 2, 4, 5])
def test_boundary_cannot_borrow_later_original_completion(end):
    ledger, evidence, flush, args = fixture()
    ledger.observe(evidence)
    flush['turn_end_card_cursor'] = end
    with pytest.raises(ValueError):
        ledger.consume_flush(flush, **args)
    assert ledger.cursor == 0


def test_completion_duplicate_or_post_completion_diagnostic_rejected_in_observe():
    for stage in ('operation_completed', 'late_callback'):
        ledger, evidence, _, _ = fixture()
        duplicate = deepcopy(evidence['turn_end_card_events'][2])
        if stage != 'operation_completed':
            for key in ('first_cursor', 'disposition', 'target_pile', 'play_cancelled'):
                duplicate.pop(key)
        duplicate.update(cursor=6, stage=stage)
        evidence['turn_end_card_events'].append(duplicate)
        with pytest.raises(ValueError, match='extended after completion'):
            ledger.observe(evidence)


def test_observation_is_frozen_and_changed_prefix_is_rejected():
    ledger, evidence, _, _ = fixture()
    ledger.observe(evidence)
    evidence['turn_end_card_events'][0]['card_ref'] = 'changed'
    with pytest.raises(ValueError, match='history prefix'):
        ledger.observe(evidence)


@pytest.mark.parametrize('field,value', [('upgrade', False), ('ordinal', 0.0),
                                        ('caused_by_ethereal', 0), ('play_cancelled', 0)])
def test_consumed_prefix_rejects_equal_valued_type_rewrites(field, value):
    ledger, evidence, flush, args = fixture()
    ledger.observe(evidence)
    ledger.consume_flush(flush, **args)
    evidence['turn_end_card_events'][2 if field in ('caused_by_ethereal', 'play_cancelled') else 0][field] = value
    with pytest.raises(ValueError, match='history prefix'):
        ledger.observe(evidence)
    assert ledger.cursor == 6


@pytest.mark.parametrize('pending', [None, [{'operation_id': 1, 'status': 'failed'}]])
def test_pending_or_missing_pending_list_rejects(pending):
    ledger, evidence, _, _ = fixture()
    evidence['pending_turn_end_cards'] = pending
    with pytest.raises(ValueError, match='pending'):
        ledger.observe(evidence)


def test_interleaved_diagnostics_keep_authorization_fifo_and_global_completion_cursor():
    ledger, evidence, flush, args = fixture()
    original = evidence['turn_end_card_events']
    order = [0, 3, 1, 4, 5, 2]
    remap = {old: new for new, old in enumerate(order)}
    rows = [deepcopy(original[i]) for i in order]
    for index, row in enumerate(rows):
        row['cursor'] = index
        if 'first_cursor' in row:
            row['first_cursor'] = remap[row['first_cursor']]
    evidence['turn_end_card_events'] = rows
    ledger.observe(evidence)
    hand, proofs = ledger.consume_flush(flush, **args)
    assert hand == [82] and [p.card_id for p in proofs] == [80, 81]


@pytest.mark.parametrize('round_increment', [0, 1])
def test_later_same_card_needs_new_operation_and_next_native_flush(round_increment):
    ledger, evidence, flush, args = fixture()
    later = deepcopy(evidence['turn_end_card_events'])
    for row in later:
        row['cursor'] += 6
        row['operation_id'] += 2
        row['round'] += round_increment
        if 'first_cursor' in row:
            row['first_cursor'] += 6
    evidence['turn_end_card_events'] += later
    ledger.observe(evidence)
    assert ledger.consume_flush(flush, flush_index=0, **args)[0] == [82]
    assert ledger.cursor == 6
    with pytest.raises(ValueError, match='unconsumed'):
        ledger.require_idle()
    assert ledger.consume_flush({**flush, 'round': 4 + round_increment, 'turn_end_card_cursor': 12},
                                flush_index=1, **{**args, 'source_round': 4 + round_increment})[0] == [82]
    ledger.require_idle()


def test_duplicate_mapping_absent_card_and_untyped_metadata_reject():
    for mode in ('alias', 'missing', 'metadata'):
        ledger, evidence, flush, args = fixture()
        ledger.observe(evidence)
        if mode == 'alias':
            args['card_refs'][81] = args['card_refs'][80]
        elif mode == 'missing':
            args['previous_hand'].remove(81)
        else:
            args['before_cards'][args['card_refs'][80]]['upgrade'] = False
        with pytest.raises(ValueError):
            ledger.consume_flush(flush, **args)
        assert ledger.cursor == 0


def test_extra_turn_same_round_requires_next_native_flush_index():
    ledger, evidence, flush, args = fixture()
    ledger.observe(evidence)
    ledger.consume_flush(flush, flush_index=0, **args)
    extra_args = {**args, 'previous_hand': [82]}
    for index in (None, 0, 2, True, 1.0):
        with pytest.raises(ValueError, match='flush (index|round) mismatch'):
            ledger.consume_flush(flush, flush_index=index, **extra_args)
    remaining, proofs = ledger.consume_flush(flush, flush_index=1, **extra_args)
    assert remaining == [82] and proofs == ()
