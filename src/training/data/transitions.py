"""Versioned TD certificates, bound to native IR positions and public rewards.

A retained array is not a transition log. Raw certificates compare every native
boundary, including automatic actions. Legacy certificates instead require the
published serial Executor protocol and pinned IR; restore crossings stay masked.
"""

import hashlib
import json
import math
from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from encoding.vocabulary import Vocabulary
from game.observation import ObservationAdapter
from policy.returns import BOSS_REWARD, FLOOR_REWARD, VICTORY_REWARD, _Progress, _progress
from policy.trace_input import ArrayTraceStep, PolicyStep
from replay.playback.projection import boundary_projection
from training.data.replay import _abandoned_intervals, validate_trace_records

FORMAT = 'autospire-certified-transitions-v1'


@dataclass(frozen=True)
class CertifiedTransition:
    decision_index: int
    record_order: int
    action: tuple[str, ...]
    reward: float | None
    next_index: int | None
    terminated: bool
    truncated: bool
    td_valid: bool
    segment: int
    reason: str | None
    evidence: str
    interval_orders: tuple[int, ...]


@dataclass(frozen=True)
class CertifiedTrajectory:
    run_hash: str
    seed_hash: str
    record_orders: tuple[int, ...]
    transitions: tuple[CertifiedTransition, ...]
    mc_returns: tuple[float, ...] | None
    final_after: dict[str, Any] | None
    metadata: dict[str, Any]


def _retained_orders(program: dict[str, Any]) -> list[int]:
    instructions = program['instructions']
    intervals = _abandoned_intervals(instructions)
    return [order for order, instruction in enumerate(instructions)
            if instruction['op'] == 'action'
            and not any(start <= order < stop for start, stop in intervals)]


def _validate_mapping(program: dict[str, Any], steps: Sequence[PolicyStep],
                      orders: Sequence[int]) -> list[int]:
    retained = _retained_orders(program)
    decisions = [order for order in retained
                 if program['instructions'][order].get('metadata', {}).get('origin') != 'automatic']
    expected = decisions + ([len(program['instructions'])] if steps and steps[-1].space.terminal else [])
    if not decisions or list(orders) != expected or len(steps) != len(expected):
        raise ValueError('array decision positions differ from retained IR')
    for step, order in zip(steps, orders, strict=True):
        if step.space.terminal:
            if step.action is not None:
                raise ValueError('terminal array contains action')
            continue
        instruction = program['instructions'][order]
        command = dict(cmd='action', action=instruction['action'], args=instruction['args'])
        if step.action != step.space.tokens(command, revision=step.space.revision):
            raise ValueError('array action differs from retained IR')
    return retained


class _ProgressReward:
    def __init__(self) -> None:
        self.previous: _Progress | None = None
        self.floors: dict[int, int] = {}
        self.baseline = 0
        self.boss: tuple[int, int] | None = None
        self.defeated: set[tuple[int, int]] = set()
        self.score = 0.0
        self.valid = True

    def advance(self, row: _Progress | None, *, victory: bool = False) -> float | None:
        previous = self.previous
        if (not self.valid or row is None or (previous is not None and (
                row.act < previous.act or row.act > previous.act + 1
                or (row.act == previous.act and row.floor < previous.floor)))):
            self.valid = False
            return None
        if previous is None:
            self.baseline = row.floor
        self.floors[row.act] = max(self.floors.get(row.act, 0), row.floor)
        position = row.act, row.floor
        if self.boss is not None and (victory or (row.phase != 'game_over'
                and (position != self.boss or row.phase == 'reward_screen'))):
            self.defeated.add(self.boss)
            self.boss = None
        if row.room == 'Boss' and row.phase == 'combat_play':
            self.boss = position
        self.previous = row
        self.score = (FLOOR_REWARD * (sum(self.floors.values()) - self.baseline)
                      + BOSS_REWARD * len(self.defeated) + VICTORY_REWARD * victory)
        return self.score


def _reward(steps: Sequence[PolicyStep], vocabulary: Vocabulary, *,
            tracker: _ProgressReward | None = None) -> float | None:
    rows = [_progress(step.array_scene if isinstance(step, ArrayTraceStep) else step.observation,
                      vocabulary) for step in steps]
    return _progress_reward(rows, steps[-1].space.terminal, steps[-1].terminal_outcome,
                            tracker=tracker)


def _progress_reward(rows: Sequence[_Progress | None], terminal: bool,
                     outcome: float | None, *, tracker: _ProgressReward | None = None,
                     ) -> float | None:
    if not rows or (terminal and outcome not in (0, 1)):
        return None
    tracker = _ProgressReward() if tracker is None else tracker
    baseline = tracker.advance(rows[0])
    for index, row in enumerate(rows[1:], start=1):
        tracker.advance(row, victory=index == len(rows) - 1 and outcome == 1)
    return tracker.score - baseline if tracker.valid and baseline is not None else None


def _returns(transitions: Sequence[CertifiedTransition]) -> tuple[float, ...] | None:
    if not transitions or not transitions[-1].terminated or not all(t.td_valid for t in transitions):
        return None
    total = 0.0
    values = []
    for transition in reversed(transitions):
        assert transition.reward is not None
        total += transition.reward
        values.append(total)
    return tuple(reversed(values))


def certify_records(row: dict[str, Any], program: dict[str, Any],
                    records: list[dict[str, Any]], *, steps: Sequence[PolicyStep],
                    orders: Sequence[int]) -> CertifiedTrajectory:
    """Certify a complete native export against the exact prepared decision mapping.

    Missing/corrupt record identity is an error; an unproven individual boundary
    masks only its interval. Final nonterminal after is retained as evidence, not
    silently promoted to a next-decision V input.
    """
    validate_trace_records(program, records)
    if any(type(record.get('order')) is not int or record['order'] != order
           for order, record in enumerate(records)):
        raise ValueError('native record order is incomplete')
    retained = _validate_mapping(program, steps, orders)
    for order in retained:
        if records[order].get('executed') is not True:
            raise ValueError('unexecuted native record')
    vocabulary = Vocabulary.from_observations(())
    # Encode automatic frames as real observations without making them labels.
    adapter = ObservationAdapter(game_build='24724944', ascension=row['ascension'])
    from game.actions import ActionSpace
    from policy.trace_input import TraceStep

    def raw_step(raw: dict[str, Any]) -> TraceStep:
        outcome = float(raw['victory']) if raw.get('decision') == 'game_over' else None
        return TraceStep(adapter.encode(raw), ActionSpace.from_response(raw), terminal_outcome=outcome)

    transitions = []
    tracker = _ProgressReward()
    previous_segment = 0
    segments = _record_segments(program['instructions'])
    decisions = [order for order in orders if order < len(records)]
    for index, order in enumerate(decisions):
        next_order = decisions[index + 1] if index + 1 < len(decisions) else len(records)
        interval = retained[bisect_left(retained, order):bisect_left(retained, next_order)]
        frames = [records[order]['observation']]
        reason = None
        previous = None
        for position in interval:
            record = records[position]
            before, after = record['observation'], record['after']
            if previous is not None and boundary_projection(previous, ascension=row['ascension']) != (
                    boundary_projection(before, ascension=row['ascension'])):
                reason = 'boundary_mismatch'
            frames.extend((before, after))
            previous = after
        if index + 1 < len(decisions):
            next_raw = records[next_order]['observation']
            if boundary_projection(frames[-1], ascension=row['ascension']) != boundary_projection(
                    next_raw, ascension=row['ascension']):
                reason = 'boundary_mismatch'
            frames.append(next_raw)
        if any(instruction['op'] == 'restore' for instruction in program['instructions'][order:next_order]):
            reason = 'restore_boundary'
        terminated = frames[-1].get('decision') == 'game_over'
        truncated = index + 1 == len(decisions) and not terminated
        if truncated:
            reason = reason or 'missing_next_decision'
        segment = segments[order]
        if segment != previous_segment:
            tracker = _ProgressReward()
        previous_segment = segment
        reward = _reward([raw_step(raw) for raw in frames], vocabulary, tracker=tracker)
        if reward is None:
            reason = reason or 'unknown_reward'
        if reason in ('restore_boundary', 'boundary_mismatch'):
            reward = None
        action = steps[index].action
        assert action is not None
        transitions.append(CertifiedTransition(index, order, action, reward,
            index + 1 if index + 1 < len(decisions) else None, terminated, truncated,
            reason is None, segment, reason,
            'native-boundaries-v1', tuple(interval)))
    return CertifiedTrajectory(row['run_hash'], row['seed_hash'], tuple(orders), tuple(transitions),
        _returns(transitions), records[retained[-1]]['after'] if retained else None,
        dict(records_sha256=hashlib.sha256(_encode(records)).hexdigest(),
             ir_sha256=hashlib.sha256(_encode(program)).hexdigest(),
             source_sha256=row.get('source', {}).get('sha256'),
             source_win=row.get('source', {}).get('win'), source_reload=None,
             ir_restore=segments[-1],
             native_result=('victory' if frames[-1].get('victory') else 'death')
                           if transitions[-1].terminated else None))


def _encode(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def certify_prepared(item: dict[str, Any], package: dict[str, Any], *,
                     steps: Sequence[PolicyStep], orders: Sequence[int],
                     vocabulary: Vocabulary) -> CertifiedTrajectory:
    """Certify legacy arrays with a pinned, successfully published serial execution.

    The v3 Executor obtains each before from its current frame and updates that
    same frame after request. Captures leave it intact; restore changes the hidden
    state and is deliberately NOT bridged even when public observations match.
    """
    proof = item['provenance'].get('export_verification', {})
    verification = package['verification']
    runtime = proof.get('runtime_identity', {})
    mode = proof.get('mode')
    valid = (proof.get('source_key') == verification['key']
             and _supported_executor(item['provenance'], runtime)
             and runtime.get('protocol') == 'autospire-replay-records-v3')
    if mode in ('frozen', 'export'):
        valid = (valid and proof.get('passes') == 1 and proof.get('replay_status') == 'completed'
                 and proof.get('verification_status') == 'not_run')
        if mode == 'frozen':
            valid = valid and runtime == verification['identity']
    elif mode == 'reverify':
        valid = valid and proof.get('passes') == 2 and isinstance(proof.get('digest'), str)
    else:
        valid = False
    declared = item['provenance'].get('runtime', {}).get('identities')
    if declared is not None:
        valid = valid and runtime == {k: v for k, v in declared.items() if k != 'compiler'}
    if not valid:
        raise ValueError('missing or mismatched native execution evidence')
    program = package['program']
    retained = _validate_mapping(program, steps, orders)
    instructions = program['instructions']
    segments = _record_segments(instructions)
    decisions = [order for order in orders if order < len(instructions)]
    transitions = []
    tracker = _ProgressReward()
    previous_segment = 0
    for index, order in enumerate(decisions):
        has_next = index + 1 < len(decisions)
        next_order = decisions[index + 1] if has_next else len(instructions)
        terminated = not has_next and len(steps) > len(decisions) and steps[-1].space.terminal
        reason = None
        if any(instruction['op'] == 'restore' for instruction in instructions[order:next_order]):
            reason = 'restore_boundary'
        if not has_next and not terminated:
            reason = reason or 'missing_final_after'
        endpoint = steps[index + 1] if has_next else steps[-1]
        segment = segments[order]
        if segment != previous_segment:
            tracker = _ProgressReward()
        previous_segment = segment
        reward = (_reward((steps[index], endpoint), vocabulary, tracker=tracker)
                  if has_next or terminated else None)
        if reward is None:
            reason = reason or 'unknown_reward'
        if reason in ('restore_boundary', 'boundary_mismatch'):
            reward = None
        action = steps[index].action
        assert action is not None
        transitions.append(CertifiedTransition(index, order, action, reward,
            index + 1 if has_next else None, terminated, not has_next and not terminated,
            reason is None, segment, reason, 'serial-executor-v3',
            tuple(retained[bisect_left(retained, order):bisect_left(retained, next_order)])))
    row = item['row']
    source = row.get('source', {})
    metadata = dict(entry_sha256=item['entry']['sha256'],
                    source_sha256=source.get('sha256'), source_win=source.get('win'),
                    source_reload=None,
                    ir_restore=sum(instruction['op'] == 'restore' for instruction in instructions),
                    search_attempts=item['provenance'].get('status', {}).get('search_attempts'),
                    package_sha256=item['provenance'].get('package_sha256'),
                    native_result=('victory' if steps[-1].terminal_outcome == 1 else 'death')
                                  if terminated else None,
                    execution=proof)
    result = CertifiedTrajectory(row['run_hash'], row['seed_hash'], tuple(orders), tuple(transitions),
                                 _returns(transitions), None, metadata)
    native_evidence = item['provenance'].get('transition_evidence')
    return (result if native_evidence is None else
            _with_native_evidence(result, program, native_evidence))


def write_transition_sidecar(path: Path, trajectories: Sequence[CertifiedTrajectory], *,
                             dataset_fingerprint: str) -> None:
    """Atomically publish a separate artifact; never rewrite the prepared corpus."""
    from training.data.cache import _publish

    payload = dict(format=FORMAT, dataset_fingerprint=dataset_fingerprint,
                   trajectories=[asdict(trajectory) for trajectory in trajectories])
    # The reader validates the same contract before publication as after loading.
    _parse_sidecar(payload, dataset_fingerprint)
    checksum = hashlib.sha256(_encode(payload)).hexdigest()
    path.parent.mkdir(parents=True, exist_ok=True)
    _publish(path, _encode(dict(payload, sha256=checksum)))


def _object(value: object) -> dict[str, Any]:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValueError('invalid certificate object')
    return dict(value)


def _integer(value: object) -> int:
    if type(value) is not int or value < 0:
        raise ValueError('invalid certificate index')
    return value


def _string(value: object) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError('invalid certificate string')
    return value


def _sequence(value: object) -> list[Any]:
    if not isinstance(value, (list, tuple)):
        raise ValueError('invalid certificate sequence')
    return list(value)


def _boolean(value: object) -> bool:
    if type(value) is not bool:
        raise ValueError('invalid certificate flag')
    return value


def _number(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError('invalid certificate reward')
    if not math.isfinite(value) or value < 0:
        raise ValueError('invalid certificate reward')
    return float(value)


def _parse_sidecar(payload: dict[str, Any], fingerprint: str) -> dict[str, CertifiedTrajectory]:
    if payload.get('format') != FORMAT:
        raise ValueError('unsupported transition sidecar format')
    if payload.get('dataset_fingerprint') != fingerprint:
        raise ValueError('transition sidecar dataset identity mismatch')
    result = {}
    for raw in _sequence(payload['trajectories']):
        data = _object(raw)
        run_hash = _string(data['run_hash'])
        orders = tuple(_integer(order) for order in _sequence(data['record_orders']))
        if not orders or list(orders) != sorted(set(orders)):
            raise ValueError('invalid certificate original positions')
        transitions = []
        for index, raw_transition in enumerate(_sequence(data['transitions'])):
            t = _object(raw_transition)
            next_index = None if t['next_index'] is None else _integer(t['next_index'])
            reason = None if t['reason'] is None else _string(t['reason'])
            reward = None if t['reward'] is None else _number(t['reward'])
            transition = CertifiedTransition(_integer(t['decision_index']), _integer(t['record_order']),
                tuple(_string(token) for token in _sequence(t['action'])), reward, next_index,
                _boolean(t['terminated']), _boolean(t['truncated']), _boolean(t['td_valid']),
                _integer(t['segment']), reason, _string(t['evidence']),
                tuple(_integer(order) for order in _sequence(t['interval_orders'])))
            if (index >= len(orders) or transition.decision_index != index
                    or transition.record_order != orders[index] or not transition.action
                    or (next_index is not None and next_index != index + 1)
                    or (transition.terminated and (transition.truncated or next_index is not None))
                    or (transition.truncated and next_index is not None)
                    or transition.td_valid != (reason is None)
                    or (transition.td_valid and (reward is None
                        or (next_index is None and not transition.terminated)))
                    or transition.evidence not in ('native-boundaries-v1', 'serial-executor-v3')
                    or not transition.interval_orders
                    or transition.interval_orders[0] != orders[index]
                    or list(transition.interval_orders) != sorted(set(transition.interval_orders))):
                raise ValueError('inconsistent transition certificate')
            transitions.append(transition)
        if not transitions or len(orders) not in (len(transitions), len(transitions) + 1):
            raise ValueError('invalid certificate decision count')
        if any(t.next_index is not None and t.next_index >= len(transitions) for t in transitions):
            raise ValueError('certificate successor is not a decision')
        mc = (None if data['mc_returns'] is None else
              tuple(_number(value) for value in _sequence(data['mc_returns'])))
        if mc != _returns(transitions):
            raise ValueError('inconsistent MC certificate')
        if run_hash in result:
            raise ValueError('duplicate certificate source')
        result[run_hash] = CertifiedTrajectory(run_hash, _string(data['seed_hash']), orders,
            tuple(transitions), mc, None if data['final_after'] is None else _object(data['final_after']),
            _object(data['metadata']))
    return result


def load_transition_sidecar(path: Path, *, dataset_fingerprint: str
                            ) -> dict[str, CertifiedTrajectory]:
    """Read fail-closed certificates, keyed by source identity (never implicit order)."""
    try:
        payload = _object(json.loads(path.read_bytes()))
        checksum = payload.pop('sha256')
        if checksum != hashlib.sha256(_encode(payload)).hexdigest():
            raise ValueError('transition sidecar content hash mismatch')
        return _parse_sidecar(payload, dataset_fingerprint)
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f'invalid transition sidecar: {error}') from error


def _supported_executor(provenance: dict[str, Any], runtime: dict[str, Any]) -> bool:
    executor = runtime.get('executor')
    if executor == 'autospire-replay-executor-v1':
        return True
    # Audited production snapshot from the initial content-fingerprinted runtime.
    # execution.py is byte-identical to declared Executor v1; do not generalize
    # arbitrary SHA-looking versions into execution-contract compatibility.
    if executor != '98887a8d6a9eb53b05db403fe33ff6e3c3bc48082d8119892d2ec2d6fb8dc92c':
        return False
    descriptor = provenance.get('runtime', {})
    path = descriptor.get('snapshot')
    if not isinstance(path, str):
        return False
    snapshot = Path(path)
    try:
        manifest = _object(json.loads((snapshot / 'snapshot.json').read_bytes()))
        if (hashlib.sha256(_encode(manifest)).hexdigest() != descriptor.get('snapshot_identity')
                or snapshot.name != descriptor.get('snapshot_identity')):
            return False
        relative = 'snapshot/src/replay/playback/execution.py'
        expected = '4b40e7d2b5e040914c87ea4e92ab8b143328fc4e3233ae242608bc0e4f36fbd9'
        return (manifest.get(relative) == expected
                and hashlib.sha256((snapshot / relative).read_bytes()).hexdigest() == expected)
    except (OSError, TypeError, ValueError):
        return False


class TransitionEvidenceStream:
    """Bounded raw-frame retention alongside the existing IR/array converter.

    The caller feeds only records accepted by TraceRecordStream and publishes
    evidence only after that converter and native publication both succeed.
    """

    def __init__(self, program: dict[str, Any]) -> None:
        self._program = program
        self._retained = set(_retained_orders(program))
        self._actions: list[dict[str, Any]] = []
        self._order = 0
        self._final_after: dict[str, Any] | None = None
        self._finished = False

    def feed(self, record: dict[str, Any]) -> None:
        if self._finished or record.get('order') != self._order:
            raise ValueError('transition evidence stream order is incomplete or closed')
        if self._order in self._retained:
            before, after = record['observation'], record['after']
            self._actions.append(dict(order=self._order,
                before_sha256=hashlib.sha256(_encode(before)).hexdigest(),
                after_sha256=hashlib.sha256(_encode(after)).hexdigest(),
                before_progress=_raw_progress(before), after_progress=_raw_progress(after)))
            self._final_after = after
        self._order += 1

    def finish(self) -> dict[str, Any]:
        if self._finished or self._order != len(self._program['instructions']):
            raise ValueError('transition evidence stream is incomplete or closed')
        self._finished = True
        result = dict(format='autospire-native-transition-evidence-v1',
                      ir_sha256=hashlib.sha256(_encode(self._program)).hexdigest(),
                      actions=self._actions, final_after=self._final_after)
        self._final_after = None
        return dict(result, sha256=hashlib.sha256(_encode(result)).hexdigest())


def _raw_progress(raw: dict[str, Any]) -> dict[str, Any]:
    context = raw.get('context', {})
    return dict(act=context.get('act'), floor=context.get('floor'),
                room=context.get('room_type'), phase=raw.get('decision'),
                outcome=float(raw['victory']) if raw.get('decision') == 'game_over' else None)


def _evidence_progress(value: object) -> _Progress | None:
    data = _object(value)
    if (type(data.get('act')) is not int or type(data.get('floor')) is not int
            or data['act'] < 1 or data['floor'] < 0
            or not isinstance(data.get('room'), str) or not isinstance(data.get('phase'), str)):
        return None
    return _Progress(data['act'], data['floor'], data['room'], data['phase'])


def _with_native_evidence(result: CertifiedTrajectory, program: dict[str, Any],
                          raw_evidence: object) -> CertifiedTrajectory:
    evidence = _object(raw_evidence)
    checksum = evidence.pop('sha256')
    if checksum != hashlib.sha256(_encode(evidence)).hexdigest():
        raise ValueError('native transition evidence content hash mismatch')
    if (evidence.get('format') != 'autospire-native-transition-evidence-v1'
            or evidence.get('ir_sha256') != hashlib.sha256(_encode(program)).hexdigest()):
        raise ValueError('native transition evidence IR identity mismatch')
    actions = [_object(row) for row in _sequence(evidence['actions'])]
    retained = _retained_orders(program)
    if [row.get('order') for row in actions] != retained:
        raise ValueError('native transition evidence action positions mismatch')
    by_order = {row['order']: row for row in actions}
    final_after = _object(evidence['final_after']) if actions else None
    if final_after is not None and (
            hashlib.sha256(_encode(final_after)).hexdigest() != actions[-1]['after_sha256']
            or _raw_progress(final_after) != actions[-1]['after_progress']):
        raise ValueError('native final after identity mismatch')
    transitions = []
    tracker = _ProgressReward()
    previous_segment = 0
    for transition in result.transitions:
        interval = [by_order[order] for order in transition.interval_orders]
        reason = transition.reason if transition.reason != 'unknown_reward' else None
        for previous, following in zip(interval, interval[1:]):
            if previous['after_sha256'] != following['before_sha256']:
                reason = reason or 'boundary_mismatch'
        progress = [interval[0]['before_progress']]
        for action in interval:
            progress.extend((action['before_progress'], action['after_progress']))
        if transition.next_index is not None:
            following = by_order[result.record_orders[transition.next_index]]
            if interval[-1]['after_sha256'] != following['before_sha256']:
                reason = reason or 'boundary_mismatch'
            progress.append(following['before_progress'])
        endpoint = _object(progress[-1])
        outcome = endpoint.get('outcome')
        if outcome is not None and (type(outcome) not in (int, float) or outcome not in (0, 1)):
            raise ValueError('invalid native terminal evidence')
        if transition.terminated != (endpoint.get('phase') == 'game_over'):
            raise ValueError('native terminal differs from prepared arrays')
        if transition.segment != previous_segment:
            tracker = _ProgressReward()
        previous_segment = transition.segment
        reward = _progress_reward([_evidence_progress(value) for value in progress],
                                  transition.terminated, outcome, tracker=tracker)
        if reward is None:
            reason = reason or 'unknown_reward'
        if reason in ('restore_boundary', 'boundary_mismatch'):
            reward = None
        # The final raw after is not necessarily a policy decision. Preserve it,
        # but keep a missing next-decision tail masked even when reward is known.
        transitions.append(replace(transition, reward=reward, reason=reason,
                                   td_valid=reason is None, evidence='native-boundaries-v1'))
    return replace(result, transitions=tuple(transitions), mc_returns=_returns(transitions),
                   final_after=final_after)


def _record_segments(instructions: Sequence[dict[str, Any]]) -> tuple[int, ...]:
    segment = 0
    result = []
    for instruction in instructions:
        result.append(segment)
        segment += instruction['op'] == 'restore'
    return tuple((*result, segment))
