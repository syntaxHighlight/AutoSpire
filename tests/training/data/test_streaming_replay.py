"""Streaming conversion agrees with complete exports without buffering raw records."""

import gc
import json
import weakref
from copy import deepcopy
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from replay.playback import execution, projection
from training.data.dataset import NoDecisionTrajectory, _validated_steps
from training.data.replay import TraceRecordStream, validate_trace_records, validated_trace_steps

ROW: dict[str, Any] = dict(run_hash='stream', ascension=0)


def fixture(name: str = 'card-selection') -> dict[str, Any]:
    value = json.loads((Path(__file__).parents[2] / f'fixtures/protocol/{name}.json').read_bytes())
    if not isinstance(value, dict):
        raise ValueError('fixture must be a JSON object')
    return value


def action(*, automatic: bool = False) -> dict[str, Any]:
    return dict(op='action', action='select_cards', args={'indices': '0,1'},
                metadata={'origin': 'automatic'} if automatic else {})


def control(op: str, name: str) -> dict[str, Any]:
    return dict(op=op, name=name, **({'mode': 'room'} if op == 'capture' else {}))


def program(instructions: list[dict[str, Any]]) -> dict[str, Any]:
    return dict(format='autospire-replay-ir-v5', start=dict(
        cmd='start_run', character='Ironclad', seed='stream', ascension=0,
        first_act='Overgrowth', unlock_profile='all', replay_checkpoints=True,
        replay_evidence=True, replay_reconstruction=True, replay_reward_checkpoints=False),
        instructions=instructions)


def records_for(instructions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    raw = fixture()['before']
    records = []
    for order, instruction in enumerate(instructions):
        record = dict(kind=instruction['op'], order=order,
                      metadata=deepcopy(instruction.get('metadata', {})))
        if instruction['op'] == 'action':
            record.update(executed=True, observation=deepcopy(raw), after=deepcopy(raw),
                          command=dict(cmd='replay_action', action=instruction['action'],
                                       args=deepcopy(instruction['args'])))
        else:
            record['name'] = instruction['name']
        records.append(record)
    return records


class FixtureEngine:
    """Supply public frames and native receipts to the real Executor control logic."""

    def __init__(self, engine: Path, **options: Any) -> None:
        self.epoch = 1
        self.actions = 0

    def frame(self) -> dict[str, Any]:
        raw: dict[str, Any] = fixture()['before']
        raw['autospire']['state'] = {key: value for key, value in raw.items() if key != 'autospire'}
        raw['replay_evidence'] = dict(checkpoint_epoch=self.epoch,
            reconstruction_checkpoint=dict(id=str(self.actions), stage='pre_room',
                epoch=self.epoch, save_sha256='save', build_sha256='build'))
        raw['replay_operation'] = dict(executed=True, completed=True, finished_combats=0)
        return raw

    def request(self, command: dict[str, Any]) -> dict[str, Any]:
        self.actions += command['cmd'] == 'replay_action'
        return self.frame()

    def reload_reconstruction_checkpoint(self, checkpoint_id: str, *,
                                         expected_epoch: int) -> dict[str, Any]:
        assert self.epoch == expected_epoch
        self.epoch += 1
        raw = self.frame()
        raw['replay_evidence']['restored_reconstruction_checkpoint'] = dict(
            id=checkpoint_id, stage='pre_room', save_sha256='save', build_sha256='build',
            old_epoch=expected_epoch, epoch=self.epoch)
        return raw

    def close(self) -> None:
        pass


@pytest.mark.parametrize(('instructions', 'orders'), [
    ([action(), action()], [0, 1]),
    ([action(), control('capture', 'root'), action(), control('capture', 'inner'), action(),
      control('restore', 'inner'), action(), control('restore', 'inner'), action(),
      control('restore', 'root'), action(), control('restore', 'root'), action()], [0, 12]),
    ([action(), control('capture', 'root'), action(), control('capture', 'inner'), action(),
      control('restore', 'inner'), action()], [0, 2, 6]),
    ([action(), control('capture', 'first'), action(), control('restore', 'first'), action(),
      control('capture', 'second'), action(), control('restore', 'second'), action()], [0, 4, 8]),
])
def test_live_records_match_executor_final_export(
    monkeypatch: pytest.MonkeyPatch, instructions: list[dict[str, Any]], orders: list[int],
) -> None:
    monkeypatch.setattr(execution, 'EngineClient', FixtureEngine)
    ir = program(instructions)
    stream = TraceRecordStream(ROW, ir)

    def observe(instruction: dict[str, Any], before: dict[str, Any],
                after: dict[str, Any], record: dict[str, Any]) -> None:
        # Copies simulate wire delivery: Executor's future mutations cannot help us.
        assert 'abandoned' not in record
        stream.feed(deepcopy(record))

    result = execution.replay_program(ir, Path('unused'), observer=observe)
    validate_trace_records(ir, result['records'])
    expected = validated_trace_steps(ROW, result['records'])
    assert stream.finish() == expected
    assert expected[1] == orders
    if any(instruction['op'] == 'restore' for instruction in instructions):
        # Captures themselves belong to abandoned intervals, just like Executor.
        assert any(record['kind'] == 'capture' and record.get('abandoned') is True
                   for record in result['records'])


@pytest.mark.parametrize('terminal', [False, True])
def test_pinned_ir_stream_never_projects_or_hashes_boundaries(terminal: bool) -> None:
    instructions = [action(), control('capture', 'save'), action(),
                    control('restore', 'save'), action(automatic=True), action()]
    records = records_for(instructions)
    if terminal:
        records[-1]['after'] = fixture('terminal')['state']
    for record in records[1:3]:
        record['abandoned'] = True
    expected = validated_trace_steps(ROW, records)
    with (
        patch('training.data.replay.boundary_projection',
              side_effect=AssertionError('pinned IR must not project boundaries')),
        patch.object(projection, '_projection_rows',
                     side_effect=AssertionError('pinned IR must not summarize boundaries')),
        patch('replay.playback.projection.hashlib.sha256',
              side_effect=AssertionError('pinned IR must not hash boundaries')),
    ):
        stream = TraceRecordStream(ROW, program(instructions))
        for record in records:
            stream.feed(record)
        assert stream.finish() == expected


@pytest.mark.parametrize('terminal', [False, True])
def test_automatic_controls_and_terminal_preserve_history_and_original_orders(terminal: bool) -> None:
    instructions = [action(), control('capture', 'unused'), action(automatic=True), action(),
                    action(automatic=True), control('capture', 'tail')]
    records = records_for(instructions)
    if terminal:
        records[-2]['after'] = fixture('terminal')['state']
    stream = TraceRecordStream(ROW, program(instructions))
    for record in records:
        stream.feed(record)
    actual = stream.finish()
    assert actual == validated_trace_steps(ROW, records)
    assert actual[1] == ([0, 3, len(records)] if terminal else [0, 3])
    assert (actual[0][-1].action is None) == terminal


def test_final_abandonment_skips_invalid_observations_without_waiting_for_restore() -> None:
    instructions = [action(), control('capture', 'save'), action(),
                    control('restore', 'save'), action()]
    records = records_for(instructions)
    records[2].update(observation={'bad': 'discarded'}, after={'bad': 'discarded'}, executed=False)
    stream = TraceRecordStream(ROW, program(instructions))
    for record in records:
        stream.feed(record)
    for record in records[1:3]:
        record['abandoned'] = True
    assert stream.finish() == validated_trace_steps(ROW, records)


@pytest.mark.parametrize('invalid', [False, True])
def test_orders_after_abandonment_refer_to_original_records(invalid: bool) -> None:
    instructions = [action(), control('capture', 'save'), action(),
                    control('restore', 'save'), action()]
    records = records_for(instructions)
    records[-1]['after'] = fixture('terminal')['state']
    if invalid:
        records[-1]['observation']['player']['gold'] += 1
    stream = TraceRecordStream(ROW, program(instructions))
    for record in records[:-1]:
        stream.feed(record)
    for record in records[1:3]:
        record['abandoned'] = True
    stream.feed(records[-1])
    actual = stream.finish()
    assert actual[1] == [0, 4, 5]
    if invalid:
        with pytest.raises(ValueError, match='trajectory stream, record 4: non-continuous'):
            validated_trace_steps(ROW, records)
    else:
        assert actual == validated_trace_steps(ROW, records)


def test_legacy_record_binding_keeps_control_metadata_compatibility() -> None:
    instructions = [control('capture', 'save')]
    records = records_for(instructions)
    records[0]['metadata'] = {'legacy': 'unbound'}
    validate_trace_records(program(instructions), records)
    with pytest.raises(ValueError, match='control'):
        TraceRecordStream(ROW, program(instructions)).feed(records[0])


@pytest.mark.parametrize(('index', 'field', 'value'), [
    (2, 'kind', 'capture'),
    (2, 'command', {'cmd': 'replay_action', 'action': 'end_turn', 'args': {}}),
    (2, 'metadata', {'origin': 'automatic'}),
    (1, 'name', 'other'),
    (1, 'metadata', {'changed': True}),
    (3, 'name', 'other'),
    (3, 'metadata', {'changed': True}),
])
def test_even_abandoned_records_must_match_ir(
    index: int, field: str, value: object,
) -> None:
    instructions = [action(), control('capture', 'save'), action(), control('restore', 'save')]
    records = records_for(instructions)
    records[index][field] = value
    stream = TraceRecordStream(ROW, program(instructions))
    for record in records[:index]:
        stream.feed(record)
    with pytest.raises(ValueError, match=f'trajectory stream, record {index}: .*retained IR'):
        stream.feed(records[index])
    with pytest.raises(ValueError, match='failed'):
        stream.finish()


@pytest.mark.parametrize('count', [0, 1])
def test_incomplete_stream_never_returns_partial_steps(count: int) -> None:
    instructions = [action(), action()]
    stream = TraceRecordStream(ROW, program(instructions))
    for record in records_for(instructions)[:count]:
        stream.feed(record)
    with pytest.raises(ValueError, match='complete retained IR'):
        stream.finish()
    with pytest.raises(ValueError, match='failed'):
        stream.finish()


@pytest.mark.parametrize('order', [None, -1, 1, True, 0.0])
def test_missing_or_reordered_record_order_is_rejected(order: object) -> None:
    instructions = [action(), action()]
    record = records_for(instructions)[0]
    record['order'] = order
    stream = TraceRecordStream(ROW, program(instructions))
    with pytest.raises(ValueError, match='order is incomplete'):
        stream.feed(record)


def test_duplicate_or_extra_records_and_reusing_finished_stream_are_rejected() -> None:
    instructions = [action()]
    record = records_for(instructions)[0]
    stream = TraceRecordStream(ROW, program(instructions))
    stream.feed(record)
    with pytest.raises(ValueError, match='complete retained IR'):
        stream.feed(record)
    with pytest.raises(ValueError, match='failed'):
        stream.finish()
    stream = TraceRecordStream(ROW, program(instructions))
    stream.feed(record)
    stream.finish()
    with pytest.raises(ValueError, match='already finished'):
        stream.finish()
    with pytest.raises(ValueError, match='already finished'):
        stream.feed(record)


@pytest.mark.parametrize('gap_order', [1, 2])
def test_external_records_still_reject_gaps_around_automatic_actions(gap_order: int) -> None:
    instructions = [action(), action(automatic=True), action()]
    records = records_for(instructions)
    records[gap_order]['observation']['player']['gold'] += 1
    message = f'trajectory stream, record {gap_order}: non-continuous retained trajectory'
    with pytest.raises(ValueError, match=message):
        validated_trace_steps(ROW, records)
    with pytest.raises(ValueError, match=message):
        _validated_steps(ROW, records,
                         lambda raw, ascension: projection.boundary_projection(
                             raw, ascension=ascension))
    stream = TraceRecordStream(ROW, program(instructions))
    for record in records:
        stream.feed(record)
    assert stream.finish()[1] == [0, 2]


@pytest.mark.parametrize('damage', ['command', 'unexecuted'])
@pytest.mark.parametrize('automatic', [False, True])
def test_retained_path_validation_errors_match_legacy(damage: str, automatic: bool) -> None:
    instructions = [action(), action(automatic=automatic)]
    records = records_for(instructions)
    if damage == 'command':
        # Matches the IR but is illegal at this public decision boundary.
        records[1]['command']['args'] = {'indices': '9999'}
        instructions[1]['args'] = {'indices': '9999'}
    else:
        records[1]['executed'] = False
    with pytest.raises(ValueError) as legacy:
        validated_trace_steps(ROW, records)
    stream = TraceRecordStream(ROW, program(instructions))
    stream.feed(records[0])
    with pytest.raises(ValueError) as streamed:
        stream.feed(records[1])
    assert str(streamed.value) == str(legacy.value)
    with pytest.raises(ValueError, match='failed'):
        stream.finish()


@pytest.mark.parametrize('instructions', [
    [], [action(automatic=True)], [control('capture', 'save'), control('restore', 'save')],
    [control('capture', 'save'), action(), control('restore', 'save')],
])
def test_no_decision_is_classified_only_after_complete_validation(
    instructions: list[dict[str, Any]],
) -> None:
    records = records_for(instructions)
    stream = TraceRecordStream(ROW, program(instructions))
    for record in records:
        stream.feed(record)
    with pytest.raises(NoDecisionTrajectory, match='no decision actions'):
        stream.finish()
    # Mark the final export as the native Executor would.
    if instructions and instructions[-1]['op'] == 'restore':
        for record in records[:-1]:
            record['abandoned'] = True
    with pytest.raises(NoDecisionTrajectory):
        validated_trace_steps(ROW, records)


@pytest.mark.parametrize('instructions', [
    [control('restore', 'unknown')],
    [control('capture', 'root'), control('capture', 'inner'), control('restore', 'root'),
     control('restore', 'inner')],
    [control('capture', 'root'), control('capture', 'root')],
    [control('capture', 'root'), control('capture', 'inner'), control('restore', 'root'),
     control('capture', 'inner')],
])
def test_invalidated_bookmarks_cannot_be_restored_or_redefined(
    instructions: list[dict[str, Any]],
) -> None:
    with pytest.raises(ValueError, match='logical save'):
        TraceRecordStream(ROW, program(instructions))


class WeakDict(dict[str, Any]):
    __slots__ = ('__weakref__',)


def test_raw_records_and_old_observations_are_released_during_conversion() -> None:
    instructions = [action() for _ in range(4)]
    stream = TraceRecordStream(ROW, program(instructions))
    previous: weakref.ReferenceType[WeakDict] | None = None
    for order in range(len(instructions)):
        record = WeakDict(records_for([action()])[0], order=order)
        before = WeakDict(record['observation'])
        after = WeakDict(record['after'])
        record.update(observation=before, after=after)
        record_ref, before_ref, after_ref = weakref.ref(record), weakref.ref(before), weakref.ref(after)
        stream.feed(record)
        del record, before, after
        gc.collect()
        assert record_ref() is None
        assert before_ref() is None
        assert after_ref() is not None  # The sole adjacent raw boundary.
        assert previous is None or previous() is None
        previous = after_ref
    steps, orders = stream.finish()
    gc.collect()
    assert previous is not None and previous() is None
    assert len(steps) == 4 and orders == [0, 1, 2, 3]
