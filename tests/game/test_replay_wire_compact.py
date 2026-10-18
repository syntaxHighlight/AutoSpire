"""Compact transport must preserve logical frames and reject stale content."""

import hashlib
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from autospire.game.replay_wire import ReplayWireDecoder
from autospire.game.wire import ProtocolError, decision_response


def packet(*, session: str = 'a', generation: int = 1, content: bool = True,
           reset: bool = True) -> dict[str, Any]:
    saved = json.dumps({'schema_version': 9, 'non_ascii': '卡牌', 'number': 1.0})
    key = hashlib.sha256(saved.encode()).hexdigest()
    identity = dict(id='bookmark-1', epoch=1, save_generation=2, save_sha256='save')
    return dict(type='decision', autospire=dict(schema='autospire-observation-v2',
        state=dict(type='decision', decision='map', player={}, context={})),
        replay_operation=dict(executed=True, completed=True),
        replay_evidence=dict(checkpoint=dict(**identity, saved_projection_ref=dict(
            content=key, session=session, generation=generation, kind='checkpoint',
            identity=dict(identity)))),
        replay_wire=dict(version=1, session=session, generation=generation, reset=reset,
                         state_keys=['decision', 'player', 'context'],
                         content={key: saved} if content else {}, retain=[key]))


def test_full_and_compact_have_identical_logical_frame_and_no_transport_metadata() -> None:
    decoder = ReplayWireDecoder()
    first = packet()
    expected = deepcopy(first)
    expected.pop('replay_wire')
    descriptor = expected['replay_evidence']['checkpoint']
    descriptor.pop('saved_projection_ref')
    descriptor['saved_projection'] = {'schema_version': 9, 'non_ascii': '卡牌', 'number': 1.0}
    expected = decision_response(expected)
    assert decision_response(decoder.decode(first)) == expected
    assert decision_response(decoder.decode(packet(content=False, reset=False))) == expected
    assert decoder.cached_bytes > 0
    assert decoder.cached_entries == 1


@pytest.mark.parametrize('damage', ['missing', 'corrupt', 'session', 'generation', 'epoch', 'kind'])
def test_invalid_references_fail_at_the_transport_boundary(damage: str) -> None:
    decoder = ReplayWireDecoder()
    decoder.decode(packet())
    bad = packet(content=False, reset=False)
    reference = bad['replay_evidence']['checkpoint']['saved_projection_ref']
    if damage == 'missing':
        reference['content'] = '0' * 64
    elif damage == 'corrupt':
        bad['replay_wire']['content'] = {reference['content']: '{}'}
    elif damage == 'session':
        reference['session'] = 'other'
    elif damage == 'generation':
        reference['generation'] = 0
    elif damage == 'epoch':
        reference['identity']['epoch'] = 99
    else:
        reference['kind'] = 'reconstruction_checkpoint'
    with pytest.raises(ProtocolError):
        decoder.decode(bad)


def test_restore_reset_retransmits_content_and_evicts_previous_generation() -> None:
    decoder = ReplayWireDecoder()
    decoder.decode(packet())
    with pytest.raises(ProtocolError):
        decoder.decode(packet(generation=2, content=False))
    decoder.decode(packet(generation=2))
    assert decoder.cached_entries == 1
    with pytest.raises(ProtocolError):
        decoder.decode(packet(generation=1, content=False, reset=False))


def test_fresh_process_and_new_session_cannot_use_previous_content() -> None:
    old = ReplayWireDecoder()
    old.decode(packet())
    fresh = ReplayWireDecoder()
    with pytest.raises(ProtocolError):
        fresh.decode(packet(content=False))
    with pytest.raises(ProtocolError):
        old.decode(packet(session='b'))
    old.prepare({'cmd': 'start_run'})
    with pytest.raises(ProtocolError):
        old.decode(packet(session='b', content=False))
    old.decode(packet(session='b'))


def test_evicted_content_and_missing_envelope_are_rejected() -> None:
    decoder = ReplayWireDecoder()
    value = packet()
    value['replay_evidence'] = {}
    value['replay_wire'].update(content={}, retain=[])
    decoder.decode(value)
    assert decoder.cached_entries == 0
    with pytest.raises(ProtocolError):
        decoder.decode(packet(content=False, reset=False))
    with pytest.raises(ProtocolError):
        decoder.decode({'type': 'decision'})


def test_consumer_mutation_does_not_modify_cached_projection() -> None:
    decoder = ReplayWireDecoder()
    frame = decoder.decode(packet())
    frame['replay_evidence']['checkpoint']['saved_projection']['number'] = 999
    later = decoder.decode(packet(content=False, reset=False))
    assert later['replay_evidence']['checkpoint']['saved_projection']['number'] == 1.0


def test_cache_rejects_oversized_content_and_too_many_entries() -> None:
    from autospire.game.replay_wire import MAX_BYTES, MAX_ENTRIES

    value = packet()
    value['replay_wire']['content'] = {'key': 'x' * (MAX_BYTES + 1)}
    with pytest.raises(ProtocolError):
        ReplayWireDecoder().decode(value)
    value = packet()
    value['replay_wire']['retain'] = [str(i) for i in range(MAX_ENTRIES + 1)]
    with pytest.raises(ProtocolError):
        ReplayWireDecoder().decode(value)


@pytest.mark.integration
def test_native_full_and_compact_preserve_restore_transcript() -> None:
    import os

    from autospire.replay_next.verification import verify_program

    configured = os.environ.get('AUTOSPIRE_ENGINE')
    if not configured:
        pytest.skip('requires the patched native engine')
    program = dict(format='autospire-replay-ir-v5', start=dict(
        cmd='start_run', character='Ironclad', seed='XLWMFZGUB1P7', ascension=8,
        first_act='UNDERDOCKS', unlock_profile='all', replay_checkpoints=True,
        replay_evidence=True, replay_reconstruction=True, replay_reward_checkpoints=False),
        instructions=[
            dict(op='action', action='choose_option', args={'option_index': 2}),
            dict(op='action', action='select_map_node', args={'col': 5, 'row': 1}),
            dict(op='capture', name='room-1', mode='room'),
            dict(op='action', action='play_card', args={'card_index': 2}),
            dict(op='restore', name='room-1'),
            dict(op='action', action='play_card', args={'card_index': 2}),
        ])
    expected = verify_program(program, Path(configured))
    for _ in range(2):  # A new process must reconstruct its own content table.
        result = verify_program(program, Path(configured), expected_digest=expected['digest'],
                                replay_wire_profile='compact_v1')
        assert result['actions'] == expected['actions']
        assert result['operation_completed'] == expected['operation_completed']


def test_client_negotiates_before_start_and_expands_before_consumers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import io

    from autospire.game.engine import EngineClient

    class Process:
        def __init__(self) -> None:
            self.stdin = io.StringIO()
            self.stdout = io.StringIO('\n'.join(json.dumps(row) for row in [
                dict(type='ready', replay_wire_version=1),
                dict(type='replay_wire_configured', version=1), packet(),
            ]) + '\n')
            self.stderr = io.StringIO()
            self.pid = 1

        def poll(self) -> int:
            return 0

        def wait(self, timeout: float | None = None) -> int:
            return 0

    process = Process()
    monkeypatch.setattr('autospire.game.engine.subprocess.Popen', lambda *a, **k: process)
    with EngineClient(tmp_path, allow_replay_checkpoints=True,
                      replay_wire_profile='compact_v1') as client:
        frame = client.request(dict(cmd='start_run', replay_checkpoints=True, replay_evidence=True))
        assert 'replay_wire' not in frame
        assert frame['replay_evidence']['checkpoint']['saved_projection']['number'] == 1.0
        commands = [json.loads(line) for line in process.stdin.getvalue().splitlines()]
        assert commands[0] == dict(cmd='configure_replay_wire', version=1)
        assert commands[1]['cmd'] == 'start_run'


@pytest.mark.integration
def test_native_compact_reused_session_republishes_checkpoint_contents() -> None:
    import os

    from autospire.game.engine import EngineClient
    from autospire.replay_next.verification import canonical_state, digest, save_identity

    configured = os.environ.get('AUTOSPIRE_ENGINE')
    if not configured:
        pytest.skip('requires the patched native engine')
    fixture = Path(__file__).parents[2] / (
        '.scratch/replay-performance/evidence/baseline/54850ea03e29d405-actual-failure.json')
    program = json.loads(fixture.read_text())

    def run(client: EngineClient) -> list[str]:
        rows = []
        frame = client.request(program['start'])
        for instruction in program['instructions']:
            if instruction['op'] != 'action':
                continue
            frame = client.request(dict(cmd='replay_action', action=instruction['action'],
                                        args=instruction['args']))
            # Existing acceptance excludes only native wall-clock save metadata.
            projections = {key: save_identity({'replay_evidence': {'checkpoint': value}}, 'capture')
                           for key, value in frame['replay_evidence'].items()
                           if isinstance(value, dict) and 'saved_projection' in value}
            rows.append(digest([canonical_state(frame), projections, frame['replay_operation']]))
        return rows

    with EngineClient(Path(configured), allow_replay_checkpoints=True,
                      allow_replay_reconstruction=True) as full:
        expected = run(full)
    with EngineClient(Path(configured), allow_replay_checkpoints=True,
                      allow_replay_reconstruction=True, allow_replay_session_reuse=True,
                      replay_wire_profile='compact_v1') as compact:
        identities = []
        for _ in range(2):
            assert run(compact) == expected
            assert compact.current is not None
            identities.append(compact.current['replay_session_id'])
            assert compact.end_replay_session()['reusable'] is True
            assert compact._replay_wire is not None
            assert compact._replay_wire.cached_entries == 0
        assert len(set(identities)) == 2


def test_shared_content_keeps_distinct_descriptor_identity_and_independent_objects() -> None:
    value = packet()
    reconstruction = deepcopy(value['replay_evidence']['checkpoint'])
    reconstruction['id'] = 'reconstruction-2'
    reference = reconstruction['saved_projection_ref']
    reference['kind'] = 'reconstruction_checkpoint'
    reference['identity']['id'] = 'reconstruction-2'
    value['replay_evidence']['reconstruction_checkpoint'] = reconstruction
    decoder = ReplayWireDecoder()
    frame = decoder.decode(value)
    ordinary = frame['replay_evidence']['checkpoint']
    reconstructed = frame['replay_evidence']['reconstruction_checkpoint']
    assert ordinary['id'] != reconstructed['id']
    assert ordinary['saved_projection'] == reconstructed['saved_projection']
    assert ordinary['saved_projection'] is not reconstructed['saved_projection']
    assert decoder.cached_entries == 1
