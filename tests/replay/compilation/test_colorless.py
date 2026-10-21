from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from game.wire import ProtocolError
from replay.compilation.budget import Budget, BudgetExceeded
from replay.compilation.colorless import owned_colorless_pick, preview_colorless
from replay.compilation.initialization import content_candidates
from replay.compilation.session import SourceCompiler
from replay.playback import execution
from replay.playback.execution import Executor


def _logs() -> list[dict[str, Any]]:
    return [dict(t='header', s=0), dict(t='potion_start', id='COLORLESS_POTION', s=1, act=1, floor=7),
            dict(t='pick', s=2, act=1, floor=7, selector='human', n_picked=1,
                 cards=[dict(c=1, id='ENTROPY', up=0)])]


@pytest.mark.parametrize('barrier', ['header', 'resume', 'remap', 'potion_start', 'play'])
def test_colorless_choice_must_be_immediately_owned(barrier: str) -> None:
    logs = _logs()
    assert owned_colorless_pick(logs, 2)
    logs.insert(2, dict(t=barrier, act=1, floor=7))
    assert not owned_colorless_pick(logs, 3)
    logs = _logs()
    logs[2]['floor'] = 8
    assert not owned_colorless_pick(logs, 2)
    logs = _logs()
    logs[2]['selector'] = 'automatic'
    assert not owned_colorless_pick(logs, 2)


def test_colorless_changes_are_lazy_and_survive_other_domain_retries() -> None:
    locked = ('COLORLESS4_EPOCH', 'COLORLESS5_EPOCH', 'REGENT3_EPOCH')
    candidates = content_candidates(locked, 'colorless', 'Regent', [])
    assert len(candidates) == len(set(candidates)) == 31
    assert all('REGENT3_EPOCH' in candidate for candidate in candidates)
    for domain in ['card', 'potion', 'relic', 'encounter']:
        assert all({'COLORLESS4_EPOCH', 'COLORLESS5_EPOCH'} <= set(candidate) for candidate in
                   content_candidates(locked, domain, 'Regent', [[], ['REGENT3_EPOCH']]))


@pytest.mark.parametrize('mode', ['match', 'unsupported', 'bad_identity', 'duplicate', 'timeout'])
def test_colorless_preview_keeps_unknown_candidates_and_respects_budget(
    monkeypatch: pytest.MonkeyPatch, mode: str,
) -> None:
    budget = Budget(seconds=10)
    locked = ('REGENT3_EPOCH',)
    projections = [()] + content_candidates((), 'colorless', 'Regent', [])
    rows = [dict(locked_epochs=list(candidate), generated_ids=[
        'ENTROPY' if candidate == ('COLORLESS4_EPOCH', 'COLORLESS5_EPOCH') else 'PURITY', 'A', 'B'])
        for candidate in projections]
    response = dict(type='replay_colorless_options', version=1, supported=True,
                    source='POTION.COLORLESS_POTION', potion_index=0, rng_counter=0, rows=rows)
    if mode == 'bad_identity':
        response['potion_index'] = 1
    if mode == 'duplicate':
        rows[-1] = rows[0]
    if mode == 'unsupported':
        response.update(supported=False, reason='patched_generation_dependency')

    class NativeTransport:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def request(self, command: dict[str, Any]) -> dict[str, Any]:
            if command['cmd'] == 'replay_colorless_options':
                if mode == 'timeout':
                    budget.seconds = 0
                return deepcopy(response)
            return dict(decision='combat_play', autospire={})

        def close(self) -> None:
            pass

    monkeypatch.setattr(execution, 'EngineClient', NativeTransport)
    executor = Executor(Path('/fake'), dict(cmd='start_run', replay_locked_epochs=list(locked)))
    session = SourceCompiler(_logs(), executor, budget)
    session.at = dict(index=1, sequence=1, attempt=0)
    if mode in {'bad_identity', 'duplicate', 'timeout'}:
        with pytest.raises(BudgetExceeded if mode == 'timeout' else ProtocolError):
            preview_colorless(session, 0)
        return
    preview_colorless(session, 0)
    assert budget.used == budget.reloads == 0
    assert len(content_candidates(locked, 'colorless', 'Regent', [])) == 31
    if mode == 'match':
        assert session.initialization_hints['colorless'] == [
            ('COLORLESS4_EPOCH', 'COLORLESS5_EPOCH', 'REGENT3_EPOCH')]
        assert session.initialization_probes[0]['ranking_only']
    else:
        assert not session.initialization_hints
