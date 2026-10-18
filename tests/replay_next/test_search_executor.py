"""Search transport misses are distinct from corrupt responses and faults."""

import sys
from pathlib import Path

import pytest

from autospire.game.wire import ProtocolError
from autospire.replay_next.execution import Executor

ENGINE = '''
import json,sys
mode='miss'
state=dict(type='decision',decision='combat_play',player={},context=dict(act=1,floor=1))
frame=dict(**state,autospire=dict(schema='autospire-observation-v2',revision='r',
    state=state,cards=[],enemies=[],legal_actions=[]),
    replay_evidence=dict(reconstruction_checkpoint=dict(id='room')),
    replay_operation=dict(executed=True,completed=True,finished_combats=0))
print(json.dumps(dict(type='ready',replay_execution_version=1,replay_search_checkpoint_version=1)),flush=True)
for line in sys.stdin:
    command=json.loads(line)
    if command['cmd']=='quit':break
    response=frame
    if command['cmd']=='start_run':mode=command['seed']
    if command['cmd']=='capture_search_checkpoint':
        response=dict(type='search_checkpoint',supported=False,reason='not_ordinary_room_entrance')
        if mode=='missing_reason':response.pop('reason')
        if mode=='wrong_type':response['supported']='false'
        if mode=='wrong_id':response=dict(type='search_checkpoint',supported=True,payload='opaque',checkpoint_id='foreign')
    if command['cmd']=='import_search_checkpoint':
        receipt=dict(version=1,reference_map={'old':'new'},source_sha256=command['source_sha256'],
                     prefix_sha256=command['prefix_sha256'],execution_identity=command['execution_identity'])
        if mode=='wrong_identity':receipt['source_sha256']='foreign'
        if mode=='aliased_map':receipt['reference_map']['other']='new'
        response=dict(frame,replay_search_restore=receipt)
    print(json.dumps(response),flush=True)
'''


def executor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str) -> Executor:
    entry = tmp_path / 'src/Sts2Headless/bin/Debug/net9.0/Sts2Headless.dll'
    entry.parent.mkdir(parents=True)
    entry.write_text(ENGINE)
    monkeypatch.setenv('AUTOSPIRE_DOTNET', sys.executable)
    return Executor(tmp_path, dict(cmd='start_run', seed=mode, character='Ironclad', ascension=0,
        replay_checkpoints=True, replay_evidence=True, replay_reconstruction=True,
        replay_reward_checkpoints=False))


def test_capture_miss_keeps_the_current_operation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    current = executor(tmp_path, monkeypatch, 'miss')
    try:
        before = current.frame
        result = current.capture_search_checkpoint(source_sha256='source', prefix_sha256='prefix',
                                                   execution_identity='runtime')
        assert result['supported'] is False
        assert current.frame is before
        assert current.failed is False
    finally:
        current.close()


@pytest.mark.parametrize('mode', ['missing_reason', 'wrong_type', 'wrong_id'])
def test_corrupt_capture_is_a_fault(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    current = executor(tmp_path, monkeypatch, mode)
    try:
        with pytest.raises(ProtocolError):
            current.capture_search_checkpoint(source_sha256='source', prefix_sha256='prefix',
                                               execution_identity='runtime')
        assert current.failed is True
    finally:
        current.close()


@pytest.mark.parametrize('mode', ['wrong_identity', 'aliased_map'])
def test_corrupt_import_is_a_fault(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    current = executor(tmp_path, monkeypatch, mode)
    try:
        with pytest.raises(ProtocolError):
            current.import_search_checkpoint('payload', source_sha256='source', prefix_sha256='prefix',
                                              execution_identity='runtime')
        assert current.failed is True
    finally:
        current.close()


HOST_ENGINE = r'''
import json,os,sys,time
session=0
mode='miss'
state=dict(type='decision',decision='combat_play',player={},context=dict(act=1,floor=1))
frame=dict(**state,autospire=dict(schema='autospire-observation-v2',revision='r',
    state=state,cards=[],enemies=[],legal_actions=[]),
    replay_evidence=dict(reconstruction_checkpoint=dict(id='room')),
    replay_operation=dict(executed=True,completed=True,finished_combats=0))
print(json.dumps(dict(type='ready',replay_execution_version=1,
    replay_search_checkpoint_version=1,replay_session_reuse_version=1)),flush=True)
for line in sys.stdin:
    wire=json.loads(line)
    if wire['cmd']=='quit':break
    if wire['cmd']=='begin_replay_session':
        session+=1
        command=wire['start']
        mode=command['seed']
    else:
        assert wire['session_id']==str(session)
        command=wire['command']
    with open(os.environ['AUTOSPIRE_TEST_COMMAND_LOG'],'a') as log:
        log.write(command['cmd']+'\n')
    response=frame
    if command['cmd']=='capture_search_checkpoint':
        if mode=='timeout':time.sleep(.4)
        response=dict(type='search_checkpoint',supported=False,reason='unsupported')
        if mode=='corrupt':response.pop('reason')
    if command['cmd']=='import_search_checkpoint':
        if mode=='timeout':time.sleep(.4)
        response=dict(frame,replay_search_restore=dict(version=1,reference_map={},
            source_sha256=command['source_sha256'],prefix_sha256=command['prefix_sha256'],
            execution_identity='foreign' if mode=='corrupt' else command['execution_identity']))
    if command['cmd']=='replay_action':
        response=dict(frame,replay_operation=dict(executed=True,completed=False,finished_combats=0))
    if command['cmd']=='end_replay_session':
        response=dict(type='replay_session_ended',reusable=True,reason='clean')
    print(json.dumps(dict(response,replay_session_id=str(session))),flush=True)
'''


def _host_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    entry = tmp_path / 'src/Sts2Headless/bin/Debug/net9.0/Sts2Headless.dll'
    entry.parent.mkdir(parents=True)
    entry.write_text(HOST_ENGINE)
    log = tmp_path / 'commands.txt'
    monkeypatch.setenv('AUTOSPIRE_DOTNET', sys.executable)
    monkeypatch.setenv('AUTOSPIRE_TEST_COMMAND_LOG', str(log))
    return log


def _start(mode: str) -> dict[str, object]:
    return dict(cmd='start_run', seed=mode, character='Ironclad', ascension=0,
                replay_checkpoints=True, replay_evidence=True, replay_reconstruction=True,
                replay_reward_checkpoints=False)


def _search(current: Executor, operation: str) -> None:
    if operation == 'capture':
        current.capture_search_checkpoint(source_sha256='source', prefix_sha256='prefix',
                                          execution_identity='runtime')
    else:
        current.import_search_checkpoint('payload', source_sha256='source', prefix_sha256='prefix',
                                         execution_identity='runtime')


def _assert_exited(pid: int) -> None:
    import os

    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


@pytest.mark.parametrize('operation', ['capture', 'import'])
@pytest.mark.parametrize('mode', ['timeout', 'corrupt'])
def test_search_fault_retires_host_and_next_session_is_clean(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operation: str, mode: str,
) -> None:
    from autospire.game.engine import EngineError
    from autospire.replay_next.host import ReplayEngineHost

    log = _host_fixture(tmp_path, monkeypatch)
    with ReplayEngineHost(tmp_path, reuse=True, timeout=5) as host:
        current = Executor(tmp_path, _start(mode), host=host)
        host.timeout = .15
        old_pid = current.client.pid
        try:
            with pytest.raises((EngineError, ProtocolError)):
                _search(current, operation)
            assert current.failed
        finally:
            current.close()
        _assert_exited(old_pid)
        assert host.retirements == 1
        assert 'end_replay_session' not in log.read_text().splitlines()
        host.timeout = 5
        replacement = Executor(tmp_path, _start('miss'), host=host)
        try:
            assert replacement.client.pid != old_pid
            _search(replacement, 'capture')
            assert not replacement.failed
            assert replacement.records == []
            assert replacement.client.last_search_restore is None
        finally:
            replacement.close()
        assert (host.launches, host.hits) == (2, 0)


@pytest.mark.parametrize('operation', ['capture', 'import'])
def test_released_search_session_cannot_touch_reused_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operation: str,
) -> None:
    from autospire.replay_next.host import ReplayEngineHost, ReplaySession

    log = _host_fixture(tmp_path, monkeypatch)
    with ReplayEngineHost(tmp_path, reuse=True) as host:
        previous = Executor(tmp_path, _start('miss'), host=host)
        _search(previous, 'import')
        old = previous.client
        assert isinstance(old, ReplaySession)
        previous.close()
        current = Executor(tmp_path, _start('miss'), host=host)
        try:
            assert current.client.pid == old.pid
            before = log.read_text()
            with pytest.raises(ProtocolError, match='released'):
                if operation == 'capture':
                    old.capture_search_checkpoint(source_sha256='source', prefix_sha256='prefix',
                                                  execution_identity='runtime')
                else:
                    old.import_search_checkpoint('payload', source_sha256='source', prefix_sha256='prefix',
                                                 execution_identity='runtime')
            assert log.read_text() == before
            assert current.client.last_search_restore is None
            _search(current, 'capture')
            assert not current.failed
        finally:
            current.close()
        assert (host.launches, host.hits) == (1, 1)
    _assert_exited(old.pid)


def test_nested_parent_capture_is_a_local_miss_without_transport(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autospire.replay_next.host import ReplayEngineHost

    log = _host_fixture(tmp_path, monkeypatch)
    with ReplayEngineHost(tmp_path, reuse=True) as host:
        current = Executor(tmp_path, _start('miss'), host=host)
        try:
            current.execute(dict(op='action', action='choose_option', args={'option_index': 0}))
            assert current.parent is not None
            before = log.read_text()
            result = current.capture_search_checkpoint(source_sha256='source', prefix_sha256='prefix',
                                                       execution_identity='runtime')
            assert result['supported'] is False
            assert result['reason'] == 'incomplete_operation'
            assert not current.failed
            assert log.read_text() == before
        finally:
            current.close()


def test_cancelled_search_owner_retires_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autospire.replay_next.host import ReplayEngineHost

    log = _host_fixture(tmp_path, monkeypatch)
    with ReplayEngineHost(tmp_path, reuse=True) as host:
        with pytest.raises(KeyboardInterrupt):
            with host.session(_start('miss')) as session:
                pid = session.pid
                session.capture_search_checkpoint(source_sha256='source', prefix_sha256='prefix',
                                                  execution_identity='runtime')
                raise KeyboardInterrupt
        _assert_exited(pid)
        assert host.retirements == 1
        assert 'end_replay_session' not in log.read_text().splitlines()
        with host.session(_start('miss')) as replacement:
            assert replacement.pid != pid


@pytest.mark.parametrize('operation', ['capture', 'import'])
def test_search_deadline_expires_before_any_transport(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operation: str,
) -> None:
    import time

    from autospire.game.wire import BudgetExceeded
    from autospire.replay_next.host import ReplayEngineHost

    log = _host_fixture(tmp_path, monkeypatch)
    deadline = time.monotonic() + 30
    with ReplayEngineHost(tmp_path, reuse=True) as host:
        current = Executor(tmp_path, _start('miss'), host=host, deadline=deadline)
        pid = current.client.pid
        before = log.read_text()
        try:
            with monkeypatch.context() as patch:
                patch.setattr('autospire.replay_next.host.time.monotonic', lambda: deadline + 1)
                with pytest.raises(BudgetExceeded):
                    _search(current, operation)
            assert current.failed
            assert log.read_text() == before
        finally:
            current.close()
        _assert_exited(pid)
        assert host.retirements == 1


@pytest.mark.parametrize('operation', ['capture', 'import'])
def test_interrupting_inflight_search_retires_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operation: str,
) -> None:
    import signal
    from types import FrameType

    from autospire.replay_next.host import ReplayEngineHost

    log = _host_fixture(tmp_path, monkeypatch)

    def cancel(signum: int, frame: FrameType | None) -> None:
        raise KeyboardInterrupt

    with ReplayEngineHost(tmp_path, reuse=True, timeout=5) as host:
        current = Executor(tmp_path, _start('timeout'), host=host)
        pid = current.client.pid
        previous_handler = signal.signal(signal.SIGALRM, cancel)
        try:
            signal.setitimer(signal.ITIMER_REAL, .1)
            with pytest.raises(KeyboardInterrupt):
                _search(current, operation)
            assert current.failed
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous_handler)
            current.close()
        assert operation + '_search_checkpoint' in log.read_text().splitlines()
        _assert_exited(pid)
        assert host.retirements == 1
        assert 'end_replay_session' not in log.read_text().splitlines()
        with host.session(_start('miss')) as replacement:
            assert replacement.pid != pid
