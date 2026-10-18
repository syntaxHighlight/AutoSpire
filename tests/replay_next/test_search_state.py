"""Restoring branch data keeps prefixes isolated and the global budget shared."""

import sys
from pathlib import Path

import pytest

from autospire.game.wire import ProtocolError
from autospire.replay_next.budget import Budget, BudgetExceeded
from autospire.replay_next.candidates import BindingError
from autospire.replay_next.compilation.session import SourceCompiler
from autospire.replay_next.execution import Executor
from autospire.replay_next.search_cache import SearchCache, SearchSnapshot
from autospire.replay_next.search_state import BranchState

ENGINE = '''
import json,sys,uuid
cards=[dict(ref=uuid.uuid4().hex,kind='CARD.STRIKE_IRONCLAD',zone='deck',index=i,upgrade=0)
       for i in range(2)]
state=dict(type='decision',decision='map_select',player={},context=dict(act=1,floor=0))
frame=dict(**state,autospire=dict(schema='autospire-observation-v2',revision='r',
    state=state,cards=cards,enemies=[],legal_actions=[]),
    replay_operation=dict(executed=True,completed=True,finished_combats=0))
epoch=1
cap=dict(id='root',stage='pre_room',epoch=1,save_sha256='save',build_sha256='build',
         saved_projection=dict(num_reloads=0))
frame['replay_evidence']=dict(checkpoint_epoch=epoch,reconstruction_checkpoint=cap)
print(json.dumps(dict(type='ready',replay_execution_version=1)),flush=True)
for line in sys.stdin:
    command=json.loads(line)
    if command['cmd']=='quit':break
    if command['cmd']=='reload_reconstruction_checkpoint':
        epoch+=1
        frame['replay_evidence']['checkpoint_epoch']=epoch
        frame['replay_evidence']['restored_reconstruction_checkpoint']=dict(
            cap,old_epoch=epoch-1,epoch=epoch)
    print(json.dumps(frame),flush=True)
'''


def test_restoring_twice_preserves_best_prefix_and_shared_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    entry = tmp_path / 'src/Sts2Headless/bin/Debug/net9.0/Sts2Headless.dll'
    entry.parent.mkdir(parents=True)
    entry.write_text(ENGINE)
    monkeypatch.setenv('AUTOSPIRE_DOTNET', sys.executable)
    logs = [dict(t='header', act=1, floor=0, s=0), dict(t='act', act=1, floor=0, s=1)]
    start = dict(cmd='start_run', seed='branch', character='Ironclad', ascension=0,
                 replay_checkpoints=True, replay_evidence=True,
                 replay_reconstruction=True, replay_reward_checkpoints=False)
    budget = Budget(limit=2)
    original = SourceCompiler(logs, Executor(tmp_path, start), budget)
    action = dict(op='action', action='choose_option', args={'option_index': 0})
    try:
        original.actions.choose(original.executor.frame['autospire']['cards'], 'card')
        original.emit(action)
        original.commit_prefix()
        snapshot = BranchState.capture(original, 1, identity='source/runtime')
        cache = SearchCache(max_entries=1)
        saved = SearchSnapshot(snapshot, 'native-payload', 'prefix-digest')
        assert cache.add(saved)
        assert cache.select(identity='source/runtime', start=start, plan={'0:card': 0}, before_index=1,
                            budget=budget, reload_limit=4) is saved
        assert cache.select(identity='another-source', start=start, plan={'0:card': 0}, before_index=1,
                            budget=budget, reload_limit=4) is None
        assert cache.select(identity='source/runtime', start=dict(start, replay_locked_epochs=['changed']),
                            plan={'0:card': 0}, before_index=1, budget=budget, reload_limit=4) is None
        assert cache.select(identity='source/runtime', start=start, plan={'0:card': 0}, before_index=0,
                            budget=budget, reload_limit=4) is None
        assert not SearchCache(max_bytes=1).add(saved)
        original.emit(action)
        original.commit_prefix()
        later = SearchSnapshot(BranchState.capture(original, 2, identity='source/runtime'),
                               'later-native-payload', 'later-prefix-digest')
        assert cache.add(later)
        assert cache.select(identity='source/runtime', start=start, plan={'0:card': 0}, before_index=1,
                            budget=budget, reload_limit=4) is None  # Cannot choose a later point.
        assert cache.evictions == 1
        cache.clear()
        assert cache.bytes == 0
        best_digest = original.transcript.digest
        for _ in range(2):
            budget.consume()
            restored = SourceCompiler(logs, Executor(tmp_path, start), budget, {'0:card': 0})
            try:
                with pytest.raises(ProtocolError, match='source or runtime differs'):
                    snapshot.restore(restored, identity='different-source')
                assert restored.executor.result()['actions'] == 0
                with pytest.raises(ProtocolError, match='missing an object reference mapping'):
                    snapshot.restore(restored, identity='source/runtime')
                old_cards = original.executor.frame['autospire']['cards']
                new_cards = restored.executor.frame['autospire']['cards']
                references = {old['ref']: new['ref'] for old, new in zip(old_cards, new_cards)}
                assert snapshot.restore(restored, identity='source/runtime', references=references) == 1
                with pytest.raises(BindingError) as conflict:
                    restored.actions.choose([], 'missing', related_refs=[new_cards[0]['ref']])
                assert conflict.value.choice_keys == {'0:card'}
                assert restored.executor.result()['actions'] == 1
                restored.emit(action)
                restored.emit(action)
                restored.commit_prefix()
                assert restored.executor.result()['actions'] == 3
                assert original.executor.result()['actions'] == 2
                assert original.transcript.digest == best_digest
                assert len(original.instructions) == 2
            finally:
                restored.executor.close()
        with pytest.raises(BudgetExceeded):
            budget.consume()
    finally:
        original.executor.close()


def test_skipped_source_restores_require_the_original_logical_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    entry = tmp_path / 'src/Sts2Headless/bin/Debug/net9.0/Sts2Headless.dll'
    entry.parent.mkdir(parents=True)
    entry.write_text(ENGINE)
    monkeypatch.setenv('AUTOSPIRE_DOTNET', sys.executable)
    logs = [dict(t='header', act=1, floor=0, s=0)]
    start = dict(cmd='start_run', seed='branch', character='Ironclad', ascension=0,
                 replay_checkpoints=True, replay_evidence=True,
                 replay_reconstruction=True, replay_reward_checkpoints=False)
    compiler = SourceCompiler(logs, Executor(tmp_path, start), Budget())
    try:
        compiler.emit(dict(op='capture', name='room', mode='room'))
        compiler.emit(dict(op='restore', name='room'))
        compiler.emit(dict(op='restore', name='room'))
        snapshot = BranchState.capture(compiler, 1, identity='source/runtime')
        cache = SearchCache()
        assert cache.add(SearchSnapshot(snapshot, 'payload', 'prefix'))
        for budget, reload_limit in ((Budget(limit=1), 4), (Budget(limit=4), 1),
                                     (Budget(limit=4, used=3), 4)):
            assert cache.select(identity='source/runtime', start=start, plan={}, before_index=1,
                                budget=budget, reload_limit=reload_limit) is None
            assert budget.reloads == 0  # A miss has not imported or charged anything.
        budget = Budget(limit=3, used=1)
        assert snapshot.affordable(budget, reload_limit=2)
        snapshot.charge(budget, reload_limit=2)
        assert (budget.used, budget.reloads) == (3, 2)
        with pytest.raises(BudgetExceeded):
            budget.consume()
    finally:
        compiler.executor.close()


def test_source_restore_keeps_discarded_plan_constraints_and_isolates_bookmark_choices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    entry = tmp_path / 'src/Sts2Headless/bin/Debug/net9.0/Sts2Headless.dll'
    entry.parent.mkdir(parents=True)
    entry.write_text(ENGINE.replace("saved_projection=dict(num_reloads=0))",
                                  "entry_act=1,entry_act_floor=0,coord=dict(col=0,row=0),"
                                  "saved_projection=dict(num_reloads=0))"))
    monkeypatch.setenv('AUTOSPIRE_DOTNET', sys.executable)
    logs = [
        dict(t='header', act=1, floor=0, s=0),
        dict(t='act', act=1, floor=0, s=1),
        dict(t='room', act=1, floor=0, s=2, kind='combat', room_type='monster', id='Test', depth=1, coord='0,0'),
        dict(t='remap', act=1, floor=0, s=3, in_process=True),
        dict(t='room', act=1, floor=0, s=4, kind='combat', room_type='monster', id='Test', depth=1, coord='0,0'),
    ]
    start = dict(cmd='start_run', seed='branch', character='Ironclad', ascension=0,
                 replay_checkpoints=True, replay_evidence=True,
                 replay_reconstruction=True, replay_reward_checkpoints=False)
    budget = Budget()
    original = SourceCompiler(logs, Executor(tmp_path, start), budget)
    try:
        original.actions.choose(original.executor.frame['autospire']['cards'], 'kept')
        point = original.source_recovery.captures[2]
        original.capture(point)
        original.actions.choose(original.executor.frame['autospire']['cards'], 'discarded')
        original.emit(dict(op='action', action='choose_option', args={'option_index': 0}))
        original.restore(3, logs[3])
        assert [choice.key for choice in original.choices] == ['0:kept']
        assert original.plan == {'0:kept': 0, '0:discarded': 0}
        snapshot = BranchState.capture(original, 4, identity='source/runtime')
        saved = SearchSnapshot(snapshot, 'payload', original.transcript.digest)
        cache = SearchCache()
        assert cache.add(saved)
        for incompatible in ({'0:kept': 0}, {'0:kept': 0, '0:discarded': 1}):
            assert cache.select(identity='source/runtime', start=start, plan=incompatible,
                                before_index=4, budget=budget, reload_limit=8) is None
            rejected = SourceCompiler(logs, Executor(tmp_path, start), budget, incompatible)
            try:
                with pytest.raises(ProtocolError, match='prefix choices differ'):
                    snapshot.restore(rejected, identity='source/runtime')
                assert rejected.executor.records == []
            finally:
                rejected.executor.close()
        plan = dict(original.plan, **{'4:future': 1})
        assert cache.select(identity='source/runtime', start=start, plan=plan,
                            before_index=4, budget=budget, reload_limit=8) is saved
        for _ in range(2):
            branch = SourceCompiler(logs, Executor(tmp_path, start), budget, plan)
            try:
                references = {old['ref']: new['ref'] for old, new in zip(
                    original.executor.frame['autospire']['cards'],
                    branch.executor.frame['autospire']['cards'], strict=True)}
                assert snapshot.restore(branch, identity='source/runtime', references=references) == 4
                assert branch.plan == plan
                kept = branch.choices[0]
                assert kept is branch.bookmarks[point.index]['choices'][0]
                assert kept.options == [0, 1]
                kept.options.append(99)
                branch.restore(3, logs[3])
                assert branch.choices[0] is kept
                assert branch.choices[0].options == [0, 1, 99]
                assert original.choices[0].options == [0, 1]
                assert original.bookmarks[point.index]['choices'][0].options == [0, 1]
            finally:
                branch.executor.close()
    finally:
        original.executor.close()


def test_byte_limit_evicts_multiple_entries_and_clear_releases_accounting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    entry = tmp_path / 'src/Sts2Headless/bin/Debug/net9.0/Sts2Headless.dll'
    entry.parent.mkdir(parents=True)
    entry.write_text(ENGINE)
    monkeypatch.setenv('AUTOSPIRE_DOTNET', sys.executable)
    logs = [dict(t='header', act=1, floor=0, s=0)]
    start = dict(cmd='start_run', seed='branch', character='Ironclad', ascension=0,
                 replay_checkpoints=True, replay_evidence=True,
                 replay_reconstruction=True, replay_reward_checkpoints=False)
    budget = Budget()
    compiler = SourceCompiler(logs, Executor(tmp_path, start), budget)
    try:
        compiler.emit(dict(op='action', action='choose_option', args={'option_index': 0}))
        compiler.commit_prefix()
        states = [BranchState.capture(compiler, 1, identity=identity) for identity in ('a', 'b', 'c')]
        first = SearchSnapshot(states[0], 'small', 'prefix')
        second = SearchSnapshot(states[1], 'small', 'prefix')
        meter = SearchCache()
        assert meter.add(first)
        first_size = meter.bytes
        assert meter.add(second)
        bound = meter.bytes
        large = SearchSnapshot(states[2], 'x' * first_size, 'prefix')
        meter.clear()
        assert meter.add(large)
        large_size = meter.bytes
        # Calibrate through the public byte counter, independently of Python's
        # platform-specific object sizes, so two entries fit but neither survives.
        bound = max(bound, large_size)
        assert large_size + first_size > bound
        cache = SearchCache(max_entries=8, max_bytes=bound)
        assert cache.add(first)
        assert cache.add(second)
        assert cache.evictions == 0
        assert cache.add(large)
        assert cache.evictions == 2
        assert cache.bytes == large_size
        assert cache.peak_bytes <= bound
        for identity in ('a', 'b'):
            assert cache.select(identity=identity, start=start, plan={}, before_index=1,
                                budget=budget, reload_limit=8) is None
        assert cache.select(identity='c', start=start, plan={}, before_index=1,
                            budget=budget, reload_limit=8) is large
        oversized = SearchSnapshot(states[0], 'x' * (bound * 2), 'prefix')
        assert not cache.add(oversized)
        assert (cache.bytes, cache.evictions) == (large_size, 2)
        peak = cache.peak_bytes
        cache.clear()
        assert cache.bytes == 0
        assert cache.peak_bytes == peak
        assert cache.select(identity='c', start=start, plan={}, before_index=1,
                            budget=budget, reload_limit=8) is None
    finally:
        compiler.executor.close()
