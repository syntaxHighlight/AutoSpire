"""Native entrance round trips and source-driven noncombat recovery."""

import json
import os
from copy import deepcopy
from pathlib import Path

import pytest

from autospire.replay_next.candidates import BindingError
from autospire.replay_next.compiler import SourceCompiler, compile_replay
from autospire.replay_next.verification import canonical_state


def boundary_facts(frame):
    return {k: frame[k] for k in ("player", "context", "decision")}


def action_guard(frame, command, ascension):
    return (canonical_state(frame), command)


def inputs(run_hash):
    root = Path(__file__).resolve().parents[2]
    manifest = root / '.local/data/replay-regression-victories-v2/manifest.json'
    engine = os.environ.get('AUTOSPIRE_ENGINE')
    if not engine or not manifest.exists():
        pytest.skip('requires pinned sources and real engine')
    source = next(r for r in json.loads(manifest.read_text())['runs'] if r['run_hash'] == run_hash)
    return source, Path(engine)


@pytest.mark.integration
@pytest.mark.parametrize('run_hash,kind', [('533e4071b34d0de8', 'EVENT.CRYSTAL_SPHERE'),
                                         ('67c977c44dbb4eac', 'ROOM.MERCHANT')])
def test_idle_entrance_and_pending_task_reload(monkeypatch, run_hash, kind):
    source, engine = inputs(run_hash)
    capture = SourceCompiler.capture
    checked = False

    def inspect(self, point):
        nonlocal checked
        capture(self, point)
        room = self.source_recovery.room(point)
        if room['kind'] != kind:
            return
        executor = self.executor
        before = deepcopy(executor.frame)
        bookmark = self.bookmarks[point.index]
        restore = dict(op='restore', name=bookmark['name'])
        ready = None
        for _ in range(2):
            executor.execute(restore)
            assert boundary_facts(executor.frame) == boundary_facts(before)
            commands = [a['command'] for a in before['autospire']['legal_actions']]
            assert commands == [a['command'] for a in executor.frame['autospire']['legal_actions']]
            # The fresh loaded frame drops combat-only transient fields left by
            # the preceding fight (stars/player_turn/etc.). Compare load-ready
            # graphs with each other, not with the earlier live-instance graph.
            if ready is not None:
                for command in commands:
                    assert action_guard(executor.frame, command, executor.start['ascension']) == action_guard(
                        ready, command, executor.start['ascension'])
            ready = deepcopy(executor.frame)
            assert executor.frame['autospire']['revision'] != before['autospire']['revision']
        if kind.startswith('EVENT.'):
            choice = self.logs[point.index + 1]
            assert choice['option_id'].endswith('.PAYMENT_PLAN')
            executor.execute(dict(op='action', action='choose_option', args={'option_index': choice['option_index']}))
            old_client = executor.client
            executor.execute(restore)
            assert executor.client is not old_client
            assert old_client._process.poll() is not None
            assert boundary_facts(executor.frame) == boundary_facts(before)
            # Transferred ancestor saves remain reusable in the new process.
            executor.execute(restore)
            assert executor.client is not old_client
        else:
            native_load = executor.client.reload_reconstruction_checkpoint

            def wrong_receipt(*args, **kwargs):
                frame = native_load(*args, **kwargs)
                frame['replay_evidence']['restored_reconstruction_checkpoint']['save_sha256'] = '0' * 64
                return frame

            monkeypatch.setattr(executor.client, 'reload_reconstruction_checkpoint', wrong_receipt)
            before_records = deepcopy(executor.records)
            with pytest.raises(ValueError, match='native restore integrity mismatch'):
                executor.execute(restore)
            assert executor.records == before_records
            with pytest.raises(ValueError, match='failed execution session'):
                executor.execute(restore)
        checked = True
        # Stop at this bounded probe. No mutated compilation is published.
        raise AssertionError('native entrance checked')

    monkeypatch.setattr(SourceCompiler, 'capture', inspect)
    with pytest.raises(AssertionError, match='native entrance checked'):
        compile_replay(source, engine, verify=True, search_limit=64, reload_limit=40)
    assert checked


@pytest.mark.integration
def test_real_merchant_reload_verifies_a_later_combat():
    source, engine = inputs('67c977c44dbb4eac')
    result = compile_replay(source, engine, verify=True, search_limit=64, reload_limit=40)
    assert result['actions'] > 0, result.get('error')
    instructions = result['program']['instructions']
    restore = next(i for i in instructions if i['op'] == 'restore' and i['metadata']['at']['sequence'] == 4745)
    assert restore['metadata']['at']['sequence'] == 4745
    assert result['program']['metadata']['end']['at']['sequence'] > 4745
    assert result['validation']['independent_replay']


@pytest.mark.integration
def test_real_repeated_event_reload_skips_unbound_discarded_suffix(monkeypatch):
    source, engine = inputs('28862481e01b6f7c')
    action = SourceCompiler.action

    def unbound(self, name, **args):
        if 245 < self.at['sequence'] < 269:
            raise BindingError('unbound discarded event action')
        action(self, name, **args)

    monkeypatch.setattr(SourceCompiler, 'action', unbound)

    def unexpected_verification(*args, **kwargs):
        raise AssertionError('verify=False must not invoke independent acceptance')

    monkeypatch.setattr('autospire.replay_next.compiler.verify_program', unexpected_verification)
    result = compile_replay(source, engine, verify=False, search_limit=64, reload_limit=40)
    assert result['completed_combats'] >= 7, result.get('error')
    restores = [i for i in result['program']['instructions']
                if i['op'] == 'restore']
    assert restores[0]['metadata']['at']['sequence'] == 269
    assert all(i['metadata']['at']['sequence'] != 245 for i in restores)
    assert result['discarded_attempts'] == []  # Discarded inputs never execute.
    assert not result['validation']['independent_replay']
    assert result['timings']['verification'] == 0
    assert result['program']['metadata']['pruning']['discarded_paths'][0]['end'] == 269
    assert result['actions'] == sum(i['op'] == 'action' for i in result['program']['instructions'])
    from autospire.replay_next.verification import verify_program

    replayed = verify_program(result['program'], engine, expected_digest=result['digest'])
    assert replayed['completed_combats'] == result['completed_combats']
    assert not any(r.get('abandoned') for r in replayed['records'] if r['kind'] == 'action')


@pytest.mark.integration
def test_finished_bookmark_reloads_twice_including_pending_reward_handoff(monkeypatch):
    source, engine = inputs('4ee455089e2ee6e2')
    capture = SourceCompiler.capture
    checked = False

    def inspect(self, point):
        nonlocal checked
        capture(self, point)
        if point.mode != 'reward':
            return
        executor = self.executor
        bookmark = self.bookmarks[point.index]
        restore = dict(op='restore', name=bookmark['name'])
        reward = next(r for r in executor.frame['autospire']['rewards'] if r['kind'] == 'card')
        executor.execute(dict(op='action', action='take_reward', args={'reward_index': reward['index']}))
        assert executor.frame['decision'] == 'card_reward'
        old_client = executor.client
        executor.execute(restore)
        assert executor.client is not old_client
        assert old_client._process.poll() is not None
        first = deepcopy(executor.frame)
        receipt = first['replay_evidence']['restored_reconstruction_checkpoint']
        assert receipt['stage'] == 'pre_finished_combat'
        assert receipt['native_reload_count'] == 1
        executor.execute(restore)
        second = executor.frame
        assert second['decision'] == 'reward_screen'
        assert boundary_facts(second) == boundary_facts(first)
        assert second['replay_evidence']['restored_reconstruction_checkpoint']['native_reload_count'] == 2
        for command in [a['command'] for a in first['autospire']['legal_actions']]:
            assert action_guard(first, command, executor.start['ascension']) == action_guard(
                second, command, executor.start['ascension'])
        checked = True
        raise AssertionError('finished bookmark checked')

    monkeypatch.setattr(SourceCompiler, 'capture', inspect)
    with pytest.raises(AssertionError, match='finished bookmark checked'):
        compile_replay(source, engine, verify=True, search_limit=64, reload_limit=40)
    assert checked
