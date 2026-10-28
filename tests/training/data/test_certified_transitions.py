"""Certification binds TD targets to native execution, rather than array adjacency."""

import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from training.data.replay import TraceRecordStream
from training.data.transitions import certify_records


def frame(name: str = 'card-selection') -> dict[str, Any]:
    data = json.loads((Path(__file__).parents[2] / f'fixtures/protocol/{name}.json').read_bytes())
    if name == 'terminal':
        return dict(data['state'])
    return dict(data['before'] if 'before' in data else data['steps'][0]['before'])


def examples() -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    before = frame()
    after = deepcopy(before)
    after['context']['floor'] = 2
    instructions: list[dict[str, Any]] = [dict(op='action', action='select_cards', args={'indices': '0,1'},
                         metadata={'origin': origin}) for origin in ('source', 'automatic', 'source')]
    records = [dict(kind='action', order=i, executed=True, completed=True, continuity=0,
                    command=dict(cmd='replay_action', action=instruction['action'],
                                 args=instruction['args']), metadata=instruction['metadata'],
                    observation=deepcopy(before if i == 0 else after),
                    after=deepcopy(after if i < 2 else frame('terminal')))
               for i, instruction in enumerate(instructions)]
    records[-1]['after']['context']['floor'] = 2
    return dict(run_hash='example', seed_hash='seed', ascension=0), records, dict(
        instructions=instructions)


def test_native_interval_includes_automatic_progress_and_real_terminal() -> None:
    row, records, program = examples()
    stream = TraceRecordStream(row, program)
    for record in records:
        stream.feed(record)
    steps, orders = stream.finish()
    result = certify_records(row, program, records, steps=steps, orders=orders)
    assert result.record_orders == (0, 2, 3)
    assert [transition.next_index for transition in result.transitions] == [1, None]
    assert [transition.td_valid for transition in result.transitions] == [True, True]
    assert [transition.reward for transition in result.transitions] == pytest.approx([0.01, 0])
    assert result.mc_returns == pytest.approx((0.01, 0))
    assert result.transitions[-1].terminated


def test_native_boundary_gap_masks_only_affected_interval_and_keeps_behavior() -> None:
    row, records, program = examples()
    records[1]['observation']['player']['gold'] += 1
    stream = TraceRecordStream(row, program)
    for record in records:
        stream.feed(record)
    steps, orders = stream.finish()
    result = certify_records(row, program, records, steps=steps, orders=orders)
    assert [t.td_valid for t in result.transitions] == [False, True]
    assert result.transitions[0].reason == 'boundary_mismatch'
    assert result.mc_returns is None


def test_last_nonterminal_after_is_retained_without_inventing_successor() -> None:
    row, records, program = examples()
    records[-1]['after'] = deepcopy(records[-1]['observation'])
    stream = TraceRecordStream(row, program)
    for record in records:
        stream.feed(record)
    steps, orders = stream.finish()
    result = certify_records(row, program, records, steps=steps, orders=orders)
    assert result.final_after == records[-1]['after']
    assert result.transitions[-1].truncated
    assert not result.transitions[-1].terminated
    assert not result.transitions[-1].td_valid
    assert result.transitions[-1].next_index is None
    assert result.mc_returns is None


def test_published_ir_certifies_existing_arrays_without_raw_frames() -> None:
    from encoding.vocabulary import Vocabulary
    from training.data.transitions import certify_prepared

    row, records, program = examples()
    stream = TraceRecordStream(row, program)
    for record in records:
        stream.feed(record)
    steps, orders = stream.finish()
    runtime = {'executor': 'autospire-replay-executor-v1',
               'protocol': 'autospire-replay-records-v3'}
    package = dict(program=program, verification=dict(key='key', identity=runtime))
    item = dict(run_hash=row['run_hash'], row=row, entry={'sha256': 'array-sha'}, provenance=dict(
        export_verification=dict(mode='frozen', source_key='key', runtime_identity=runtime,
                                 passes=1, replay_status='completed', verification_status='not_run')))
    result = certify_prepared(item, package, steps=steps, orders=orders,
                              vocabulary=Vocabulary.from_observations([s.observation for s in steps]))
    assert [t.td_valid for t in result.transitions] == [True, True]
    assert result.transitions[0].evidence == 'serial-executor-v3'
    assert result.transitions[0].interval_orders == (0, 1)
    assert result.transitions[0].reward == pytest.approx(0.01)
    assert result.final_after is None
    item['provenance']['export_verification']['source_key'] = 'wrong'
    with pytest.raises(ValueError, match='execution evidence'):
        certify_prepared(item, package, steps=steps, orders=orders,
                         vocabulary=Vocabulary.from_observations([s.observation for s in steps]))


def test_sidecar_roundtrip_rejects_changed_dataset_and_tampered_payload(tmp_path: Path) -> None:
    from training.data.transitions import load_transition_sidecar, write_transition_sidecar

    row, records, program = examples()
    stream = TraceRecordStream(row, program)
    for record in records:
        stream.feed(record)
    steps, orders = stream.finish()
    result = certify_records(row, program, records, steps=steps, orders=orders)
    path = tmp_path / 'transitions.json'
    write_transition_sidecar(path, [result], dataset_fingerprint='dataset')
    assert load_transition_sidecar(path, dataset_fingerprint='dataset') == {'example': result}
    with pytest.raises(ValueError, match='dataset identity'):
        load_transition_sidecar(path, dataset_fingerprint='other')
    payload = json.loads(path.read_bytes())
    payload['trajectories'][0]['transitions'][0]['reward'] = 100
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match='content hash'):
        load_transition_sidecar(path, dataset_fingerprint='dataset')


def test_restore_boundary_stays_masked_even_when_public_frames_match() -> None:
    from encoding.vocabulary import Vocabulary
    from training.data.transitions import certify_prepared

    row, records, _ = examples()
    instructions: list[dict[str, Any]] = [dict(op='action', action='select_cards', args={'indices': '0,1'}),
                    dict(op='capture', name='save'),
                    dict(op='action', action='select_cards', args={'indices': '0,1'}),
                    dict(op='restore', name='save'),
                    dict(op='action', action='select_cards', args={'indices': '0,1'})]
    program = dict(instructions=instructions)
    before = records[0]['observation']
    raw = [dict(kind=instruction['op'], order=i, name=instruction.get('name'),
                executed=True, observation=deepcopy(before), after=deepcopy(before),
                command=dict(cmd='replay_action', action='select_cards', args={'indices': '0,1'}))
           for i, instruction in enumerate(instructions)]
    stream = TraceRecordStream(row, program)
    for record in raw:
        stream.feed(record)
    steps, orders = stream.finish()
    runtime = dict(executor='autospire-replay-executor-v1', protocol='autospire-replay-records-v3')
    package = dict(program=program, verification=dict(key='key', identity=runtime))
    item = dict(row=row, entry={'sha256': 'array-sha'}, provenance=dict(export_verification=dict(
        mode='frozen', source_key='key', runtime_identity=runtime, passes=1,
        replay_status='completed', verification_status='not_run')))
    result = certify_prepared(item, package, steps=steps, orders=orders,
                              vocabulary=Vocabulary.from_observations([s.observation for s in steps]))
    assert result.record_orders == (0, 4)
    assert result.transitions[0].reason == 'restore_boundary'
    assert not result.transitions[0].td_valid
    assert result.transitions[1].segment == 1


def test_original_positions_survive_binary_array_loading() -> None:
    from encoding.vocabulary import Vocabulary
    from policy.trace_input import array_trace_step
    from training.data.binary_cache import (
        decode_binary_trajectory_with_orders,
        encode_binary_trajectory,
    )

    row, records, program = examples()
    stream = TraceRecordStream(row, program)
    for record in records:
        stream.feed(record)
    steps, orders = stream.finish()
    vocabulary = Vocabulary.from_observations(step.observation for step in steps)
    raw = encode_binary_trajectory([array_trace_step(step, vocabulary) for step in steps],
                                  orders, vocabulary)
    arrays, positions = decode_binary_trajectory_with_orders(raw)
    assert positions == (0, 2, 3)
    assert [step.action for step in arrays] == [step.action for step in steps]


def test_stream_evidence_preserves_automatic_boundaries_and_final_after() -> None:
    from training.data.transitions import TransitionEvidenceStream

    _, records, program = examples()
    evidence = TransitionEvidenceStream(program)
    for record in records:
        evidence.feed(record)
    result = evidence.finish()
    assert result['final_after'] == records[-1]['after']
    assert result['actions'][0]['after_sha256'] == result['actions'][1]['before_sha256']
    assert [action['order'] for action in result['actions']] == [0, 1, 2]
    assert result['actions'][0]['after_progress']['floor'] == 2


def test_new_preprocessing_evidence_checks_automatic_boundary_and_preserves_tail() -> None:
    from encoding.vocabulary import Vocabulary
    from training.data.transitions import TransitionEvidenceStream, certify_prepared

    row, records, program = examples()
    records[1]['observation']['player']['gold'] += 1
    converter = TraceRecordStream(row, program)
    collector = TransitionEvidenceStream(program)
    for record in records:
        converter.feed(record)
        collector.feed(record)
    steps, orders = converter.finish()
    runtime = dict(executor='autospire-replay-executor-v1', protocol='autospire-replay-records-v3')
    package = dict(program=program, verification=dict(key='key', identity=runtime))
    item = dict(row=row, entry={'sha256': 'array-sha'}, provenance=dict(
        transition_evidence=collector.finish(), export_verification=dict(mode='frozen',
            source_key='key', runtime_identity=runtime, passes=1, replay_status='completed',
            verification_status='not_run')))
    vocabulary = Vocabulary.from_observations([step.observation for step in steps])
    result = certify_prepared(item, package, steps=steps, orders=orders, vocabulary=vocabulary)
    assert result.transitions[0].reason == 'boundary_mismatch'
    assert result.transitions[1].td_valid
    assert result.final_after == records[-1]['after']
    item['provenance']['transition_evidence']['final_after']['player']['gold'] += 1
    with pytest.raises(ValueError, match='evidence content hash'):
        certify_prepared(item, package, steps=steps, orders=orders, vocabulary=vocabulary)


def test_boss_reward_survives_nested_selection_and_is_awarded_once() -> None:
    from game.actions import ActionSpace

    frames = [frame('combat-extended'), frame(), frame('reward-screen'), frame('terminal')]
    for raw in frames:
        raw['context'].update(act=1, floor=1, room_type='Boss')
    frames[-1]['victory'] = True
    instructions: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    for order, raw in enumerate(frames[:-1]):
        if order == 1:
            command = dict(cmd='replay_action', action='select_cards', args={'indices': '0,1'})
        else:
            space = ActionSpace.from_response(raw)
            command = dict(next(iter(space.commands.values())), cmd='replay_action')
        instructions.append(dict(op='action', action=command['action'], args=command['args']))
        records.append(dict(order=order, kind='action', executed=True, observation=raw,
                            after=frames[order + 1], command=command))
    row = dict(run_hash='boss', seed_hash='seed', ascension=0)
    program = dict(instructions=instructions)
    stream = TraceRecordStream(row, program)
    for record in records:
        stream.feed(record)
    steps, orders = stream.finish()
    result = certify_records(row, program, records, steps=steps, orders=orders)
    assert [t.reward for t in result.transitions] == pytest.approx([0, 0.1, 1])
    assert result.mc_returns == pytest.approx((1.1, 1.1, 1))
