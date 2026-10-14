"""Source-bound automatic continuations remain independently replayable."""

import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest
from jsonschema import ValidationError  # type: ignore[import-untyped]

from autospire.game.automatic import AUTOMATIC_POLICY_VERSION
from autospire.replay_next import runtime
from autospire.replay_next.artifacts import CODE, RECORD_PROTOCOL, make_package, source_report
from autospire.replay_next.budget import Budget
from autospire.replay_next.compilation.session import SourceCompiler, VerifiedPrefix
from autospire.replay_next.projection import boundary_projection, sample_projection
from autospire.replay_next.schema import FORMAT, validate_program

FIXTURE = Path(__file__).parents[1] / 'fixtures/protocol/noncombat.json'
AT = dict(index=3, sequence=3, attempt=0)


def public_state(frame: dict[str, Any]) -> dict[str, Any]:
    frame['autospire']['state'] = deepcopy({k: v for k, v in frame.items()
                                          if k not in {'autospire', 'replay_evidence'}})
    return frame


def frames() -> list[dict[str, Any]]:
    fixture = json.loads(FIXTURE.read_text())
    before = fixture['steps'][0]['before']
    proceed = deepcopy(before)
    proceed['autospire']['choices'] = proceed['autospire']['choices'][:1]
    proceed['autospire']['choices'][0]['kind'] = 'PROCEED'
    proceed['autospire']['legal_actions'] = proceed['autospire']['legal_actions'][:1]
    proceed['autospire']['revision'] = 'proceed-revision'
    after = fixture['steps'][0]['after']
    return [public_state(frame) for frame in [before, proceed, after]]


def renamed(frame: dict[str, Any]) -> dict[str, Any]:
    """A new native process publishes new refs and revisions for the same state."""
    names = {item['ref']: 'fresh:' + item['ref'] for collection in (
        'cards', 'enemies', 'potions', 'effects', 'pets', 'relics', 'orbs', 'map', 'choices'
    ) for item in (frame['autospire'].get(collection) or [])}

    def replace(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: replace(child) for key, child in value.items()}
        if isinstance(value, list):
            return [replace(child) for child in value]
        return names.get(value, value) if isinstance(value, str) else value

    result: dict[str, Any] = replace(frame)
    result['autospire']['revision'] = 'fresh:' + frame['autospire']['revision']
    return result


class NativeClient:
    def __init__(self, states: list[dict[str, Any]], *, completed: bool = True,
                 stop: str = 'external') -> None:
        self.states = deepcopy(states)
        self.current = self.states.pop(0)
        self.commands: list[dict[str, Any]] = []
        self.completed, self.stop = completed, stop
        self.closed = False

    def request(self, command: dict[str, Any]) -> dict[str, Any]:
        self.commands.append(deepcopy(command))
        if command['cmd'] == 'start_run':
            return deepcopy(self.current)
        before = deepcopy(self.current)
        self.current = self.states.pop(0)
        if command['cmd'] == 'advance':
            return deepcopy(self.current) | dict(automatic=dict(
                version=AUTOMATIC_POLICY_VERSION, stop=self.stop, steps=[dict(
                    command=before['autospire']['legal_actions'][0]['command'],
                    before=before, after=deepcopy(self.current), executed=True,
                    completed=self.completed)]))
        return deepcopy(self.current)

    def close(self) -> None:
        self.closed = True


def executor(monkeypatch: pytest.MonkeyPatch, states: list[dict[str, Any]],
             *, completed: bool = True, stop: str = 'external') -> runtime.Executor:
    client = NativeClient(states, completed=completed, stop=stop)
    monkeypatch.setattr(runtime, 'EngineClient', lambda *args, **kwargs: client)
    return runtime.Executor(Path('.'), dict(cmd='start_run', ascension=0,
                                           replay_reconstruction=True))


def checkpoint(frame: dict[str, Any], index: int = 4) -> dict[str, Any]:
    at = dict(index=index, sequence=index, attempt=0)
    expected = {key: runtime.boundary_facts(frame)[key] for key in ('act', 'floor', 'decision')}
    return dict(op='checkpoint', at=at, boundary='room', expected=expected,
                evidence={key: at for key in expected}, uncompared=[])


def program(instructions: list[dict[str, Any]]) -> dict[str, Any]:
    return dict(format=FORMAT, automatic_policy=AUTOMATIC_POLICY_VERSION,
                source=dict(id='source', sha256='a' * 64, version=7,
                            environment='declared_unmodified', character='Ironclad', ascension=0,
                            seed='seed', player=None, win_label=None),
                start=dict(cmd='start_run', character='Ironclad', seed='seed', ascension=0,
                           first_act='Overgrowth', unlock_profile='all', replay_evidence=True,
                           replay_checkpoints=True, replay_reconstruction=True,
                           replay_reward_checkpoints=False),
                instructions=instructions,
                end=dict(kind='prefix', at=instructions[-1]['at'], reason='source_eof'))


@pytest.mark.parametrize('committed', [False, True])
def test_source_continuation_fuses_only_uncommitted_action_and_replays(
        monkeypatch: pytest.MonkeyPatch, committed: bool) -> None:
    states = frames()
    for state in states:
        state['replay_evidence'] = dict(secret='proof-only-native-evidence')
    compiled = executor(monkeypatch, states)
    logs = [dict(t='header', s=0, starting_max_hp=80, starting_relics=[]),
            dict(t='act', s=1, act=1, floor=0), dict(t='decision', s=2),
            dict(t='event_proceed', s=3)]
    session = SourceCompiler(logs, compiled, Budget())
    session.action('choose_option', option_index=0)
    if committed:
        session.emit(checkpoint(compiled.frame, 2))
        prefix = VerifiedPrefix(len(session.instructions), 2, compiled.summary()['digest'])
        session.prefix = prefix
        session.prefixes.append(prefix)
    session.at = AT
    assert session.actions.process(logs[3], 3)
    if committed:
        assert session.instructions[-1]['op'] == 'advance'
        assert 'automatic' not in session.instructions[0]
    else:
        assert len(session.instructions) == 1  # Two actual commands, one flow IR operation.
        assert session.instructions[0]['automatic'][0]['at'] == AT
    session.emit(checkpoint(compiled.frame))
    ir = program(session.instructions)
    validate_program(ir)
    client = NativeClient([renamed(state) for state in states])
    monkeypatch.setattr(runtime, 'EngineClient', lambda *args, **kwargs: client)
    played = runtime.replay_program(ir, Path('.'))
    assert played['digest'] == compiled.summary()['digest']
    assert (played['actions'], played['external_actions'], played['automatic_actions']) == (2, 1, 1)
    automatic, = [record for record in played['records'] if record['kind'] == 'automatic']
    assert automatic['parent'] is None
    assert automatic['supervised'] is False
    assert 'replay_evidence' not in automatic['observation']
    assert 'proof-only-native-evidence' not in json.dumps(automatic['observation'])
    assert [command['cmd'] for command in client.commands] == ['start_run', 'action', 'advance']


@pytest.mark.parametrize('barrier', ['capture', 'checkpoint', 'restore'])
def test_automatic_cannot_fuse_across_a_bookmark_or_checkpoint(
        monkeypatch: pytest.MonkeyPatch, barrier: str) -> None:
    compiled = executor(monkeypatch, frames()[1:])
    session = SourceCompiler([dict(t='header', s=0, starting_max_hp=80, starting_relics=[])],
                             compiled, Budget())
    # These are already emitted barriers; automatic() must never mutate them or
    # reach backwards to the preceding parent action.
    session.instructions = [dict(op='action'), dict(op=barrier)]
    previous = deepcopy(session.instructions)
    session.at = AT
    session.automatic()
    assert session.instructions[:2] == previous
    assert session.instructions[-1]['op'] == 'advance'


def test_source_lookahead_action_cannot_absorb_an_earlier_continuation(
        monkeypatch: pytest.MonkeyPatch) -> None:
    compiled = executor(monkeypatch, frames())
    session = SourceCompiler([dict(t='header', s=0, starting_max_hp=80, starting_relics=[])],
                             compiled, Budget())
    session.at = dict(index=10, sequence=10, attempt=0)
    session.action('choose_option', option_index=0)
    session.at = AT
    session.automatic()
    assert session.instructions[-1]['op'] == 'advance'
    assert 'automatic' not in session.instructions[0]
    session.emit(checkpoint(compiled.frame, 11))
    ir = program(session.instructions)
    validate_program(ir)
    played = executor(monkeypatch, frames())
    for op in ir['instructions']:
        played.execute(op)
    assert played.summary() == compiled.summary()


@pytest.mark.parametrize('field,value', [
    ('guard', 'b' * 64), ('boundary', 'b' * 64), ('completed', False),
    ('executed', False), ('stop', 'budget'), ('policy', 2),
    ('args', {'option_index': 1}), ('source', 'outcome'),
])
def test_tampered_automatic_receipt_fails(monkeypatch: pytest.MonkeyPatch,
                                        field: str, value: Any) -> None:
    compiled = executor(monkeypatch, frames()[1:])
    receipt = compiled.submit_automatic(AT)
    played = executor(monkeypatch, frames()[1:])
    changed = receipt | {field: value}
    with pytest.raises(ValueError, match='automatic'):
        played.execute(dict(op='advance', at=AT, automatic=[changed]))


def test_incomplete_effect_is_bound_and_counted_without_becoming_supervision(
        monkeypatch: pytest.MonkeyPatch) -> None:
    states = frames()[1:]
    child = json.loads(FIXTURE.read_text())['steps'][9]['after']
    states.insert(1, public_state(child))
    compiled = executor(monkeypatch, states, completed=False, stop='pending')
    receipt = compiled.submit_automatic(AT)
    assert receipt['completed'] is False
    assert receipt['stop'] == 'pending'
    played = executor(monkeypatch, states, completed=False, stop='pending')
    played.execute(dict(op='advance', at=AT, automatic=[receipt]))
    assert played.summary() == compiled.summary()
    assert played.summary()['actions'] == 1
    assert played.records[0]['supervised'] is False
    assert played.records[0]['parent'] is None
    prompt = child['autospire']['prompt']
    indices = ','.join(str(candidate['index'])
                       for candidate in prompt['candidates'][:prompt['min_select']])
    nested = compiled.submit_action('select_cards',
                                    dict(indices=indices),
                                    dict(index=4, sequence=4, attempt=0))
    played.execute(nested)
    assert played.records[1]['parent'] == 0  # The automatic PROCEED owns its nested choice.
    assert played.summary() == compiled.summary()


def test_source_single_non_proceed_retains_explicit_action_and_ambiguous_set_fails(
        monkeypatch: pytest.MonkeyPatch) -> None:
    states = frames()[1:]
    states[0]['autospire']['choices'][0]['kind'] = 'CHOOSE_RELIC'
    compiled = executor(monkeypatch, states)
    logs = [dict(t='header', s=0, starting_max_hp=80, starting_relics=[])]
    session = SourceCompiler(logs, compiled, Budget())
    session.at = AT
    session.actions.process(dict(t='event_proceed'), 3)
    assert session.instructions[0]['op'] == 'action'
    assert 'automatic' not in session.instructions[0]
    assert compiled.summary()['automatic_actions'] == 0
    ambiguous = executor(monkeypatch, frames())
    session = SourceCompiler(logs, ambiguous, Budget())
    with pytest.raises(ValueError, match='ambiguous'):
        session.actions.process(dict(t='event_proceed'), 3)
    assert not session.instructions


def test_incomplete_native_terminal_cannot_be_committed_or_retried(
        monkeypatch: pytest.MonkeyPatch) -> None:
    states = frames()[1:]
    terminal = states[-1]
    terminal['decision'] = 'game_over'
    terminal['victory'] = True
    terminal['autospire']['legal_actions'] = []
    public_state(terminal)
    client = NativeClient(states, completed=False, stop='pending')
    monkeypatch.setattr(runtime, 'EngineClient', lambda *args, **kwargs: client)
    compiled = runtime.Executor(Path('.'), dict(cmd='start_run', ascension=0,
                                               replay_reconstruction=True))
    with pytest.raises(ValueError, match='terminal operation did not complete'):
        compiled.submit_automatic(AT)
    assert client.closed is True
    assert compiled.records[0]['executed'] is True
    assert compiled.records[0]['completed'] is False
    assert compiled.summary()['automatic_actions'] == 1
    count = len(client.commands)
    with pytest.raises(ValueError, match='automatic operation failed'):
        compiled.execute(checkpoint(terminal))
    with pytest.raises(ValueError, match='automatic operation failed'):
        compiled.submit_automatic(AT)
    assert len(client.commands) == count

    # A syntactically bound pending receipt still must not publish a terminal
    # claim when independent native playback reports its effect incomplete.
    pending_receipt = dict(at=AT, source='event_proceed', policy=1, action='choose_option',
        args={'option_index': 0}, decision='event_choice',
        guard=runtime.action_guard(states[0], states[0]['autospire']['legal_actions'][0]['command'], 0),
        boundary=boundary_projection(runtime.visible(terminal), ascension=0),
        executed=True, completed=False, stop='pending')
    ir = program([dict(op='advance', at=AT, automatic=[pending_receipt]), checkpoint(terminal)])
    ir['end']['kind'] = 'victory'
    client = NativeClient(states, completed=False, stop='pending')
    monkeypatch.setattr(runtime, 'EngineClient', lambda *args, **kwargs: client)
    with pytest.raises(runtime.ReplayError, match='terminal operation did not complete') as failure:
        runtime.replay_program(ir, Path('.'))
    assert failure.value.verified_instructions == 0
    assert client.closed is True


@pytest.mark.parametrize('phase', ['map', 'rewards'])
@pytest.mark.parametrize('committed', [False, True])
def test_source_bound_unique_map_or_consumed_rewards_uses_same_receipts(
        monkeypatch: pytest.MonkeyPatch, phase: str, committed: bool) -> None:
    if phase == 'map':
        fixture = json.loads((FIXTURE.parent / 'map.json').read_text())
        sole, after = fixture['before'], fixture['after']
        sole['autospire']['legal_actions'] = sole['autospire']['legal_actions'][:1]
    else:
        fixture = json.loads((FIXTURE.parent / 'reward-screen.json').read_text())
        sole = fixture['steps'][0]['before']
        sole['autospire']['legal_actions'] = [item for item in sole['autospire']['legal_actions']
                                             if item['command']['action'] == 'leave_rewards']
        sole['autospire']['rewards'] = []
        sole['autospire']['potions'] = []
        after = frames()[-1]
    states = [frames()[0], public_state(sole), public_state(after)]
    compiled = executor(monkeypatch, states)
    session = SourceCompiler([dict(t='header', s=0, starting_max_hp=80, starting_relics=[])],
                             compiled, Budget())
    session.action('choose_option', option_index=0)
    if committed:
        session.emit(checkpoint(compiled.frame, 2))
        session.prefixes.append(VerifiedPrefix(2, 2, compiled.summary()['digest']))
    session.at = AT
    command = sole['autospire']['legal_actions'][0]['command']
    session.action(command['action'], **command['args'])
    instruction = session.instructions[-1]
    receipt, = instruction['automatic']
    assert receipt['source'] == 'unique_action'
    assert receipt['action'] == command['action']
    assert receipt['args'] == command['args']
    assert instruction['op'] == ('advance' if committed else 'action')
    session.emit(checkpoint(compiled.frame))
    ir = program(session.instructions)
    played = executor(monkeypatch, [renamed(state) for state in states])
    validate_program(ir)
    for op in ir['instructions']:
        played.execute(op)
    assert played.summary() == compiled.summary()
    assert compiled.summary()['automatic_actions'] == 1
    assert compiled.summary()['actions'] == 2
    invalid = deepcopy(ir)
    op = next(op for op in invalid['instructions'] if 'automatic' in op)
    op['automatic'][0]['args'] = {'option_index': 0}
    with pytest.raises(ValidationError):
        validate_program(invalid)


def test_boundary_projection_supports_empty_and_terminal_and_normalizes_public_refs() -> None:
    states = frames()
    for frame in states:
        expected = boundary_projection(runtime.visible(frame), ascension=0)
        assert boundary_projection(runtime.visible(renamed(frame)), ascension=0) == expected
        changed = deepcopy(frame)
        changed['autospire']['state']['player']['gold'] += 1
        assert boundary_projection(runtime.visible(changed), ascension=0) != expected
    empty = deepcopy(states[1])
    empty['autospire']['legal_actions'] = []
    empty = public_state(empty)
    assert boundary_projection(runtime.visible(empty), ascension=0)
    terminal = deepcopy(empty)
    terminal['decision'] = 'game_over'
    terminal['victory'] = True
    terminal = public_state(terminal)
    assert boundary_projection(runtime.visible(terminal), ascension=0)
    with pytest.raises((TypeError, ValueError)):
        sample_projection([dict(sequence=0, observation=runtime.visible(empty), action=None)],
                          ascension=0)


def test_boundary_projection_preserves_draw_multiset_without_binding_hidden_order() -> None:
    frame = frames()[1]
    for card in frame['autospire']['cards']:
        card['zone'] = 'draw'
    expected = boundary_projection(runtime.visible(frame), ascension=0)
    changed = renamed(frame)
    changed['autospire']['cards'].reverse()
    assert boundary_projection(runtime.visible(changed), ascension=0) == expected
    changed['autospire']['cards'][0]['upgrade'] += 1
    assert boundary_projection(runtime.visible(changed), ascension=0) != expected


def test_policy_and_old_ir_are_explicitly_rejected() -> None:
    ir = program([checkpoint(frames()[-1])])
    for key, value in [('format', 'autospire-replay-ir-v3'), ('automatic_policy', 2),
                       ('automatic_policy', True)]:
        with pytest.raises(ValueError, match='version'):
            validate_program(ir | {key: value})
    with pytest.raises(ValueError, match='version'):
        validate_program({key: value for key, value in ir.items() if key != 'automatic_policy'})


def test_artifacts_bind_shared_policy_and_report_actual_command_counts(
        monkeypatch: pytest.MonkeyPatch) -> None:
    compiled = executor(monkeypatch, frames()[1:])
    receipt = compiled.submit_automatic(AT)
    cp = checkpoint(compiled.frame)
    compiled.execute(cp)
    ir = program([dict(op='advance', at=AT, automatic=[receipt]), cp])
    versions = dict(compiler='compiler', executor='executor', policy='policy',
                    protocol=RECORD_PROTOCOL)
    result = compiled.result() | dict(program=ir,
        validation=dict(structure=True, native_actions=True, source_checkpoints=True,
                        independent_replay=True), status='verified_prefix', error='source_eof',
        failure_at=AT, search_attempts=0, timings=dict(compile=0, verification=0))
    package = make_package(result, versions, 'key')
    report = source_report(dict(run_hash='source'), package)
    assert (report['actions'], report['automatic_actions'], report['external_actions']) == (1, 1, 0)
    assert 'game/automatic.py' in CODE['executor']
    assert 'game/automatic.py' in CODE['policy']
    assert RECORD_PROTOCOL == 'autospire-replay-records-v2'
    invalid = deepcopy(ir)
    invalid['instructions'][0]['automatic'][0]['executed'] = False
    with pytest.raises(ValidationError):
        validate_program(invalid)
    invalid = deepcopy(ir)
    invalid['instructions'][0]['automatic'][0]['policy'] = True
    with pytest.raises(ValidationError):
        validate_program(invalid)
