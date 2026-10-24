"""Whole-inference caching preserves decisions without persisting native probe rows."""

from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from replay.compilation import initialization
from replay.compilation.probe_cache import ProbeCache


def result() -> tuple[list[str], dict[str, Any]]:
    locked = ['RELIC1_EPOCH']
    return locked, dict(version=1, origin='inferred', mode='infer', selected=locked,
                        candidates=[locked, []], probe_count=12, reason='source_evidence_then_fewest_locked_epochs')


def test_result_hit_does_not_probe_and_is_not_mutated_by_later_ranking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[object] = []

    def infer(*args: Any, **kwargs: Any) -> tuple[list[str], dict[str, Any]]:
        calls.append(kwargs['probe_cache'])
        assert kwargs['probe_cache'].directory is None
        return deepcopy(result())

    monkeypatch.setattr(initialization, '_infer_initialization', infer)
    cache = ProbeCache(tmp_path, {'engine': 'one', 'environment': 'one'})
    logs, start = [{'t': 'header', 'seed': 'one'}], {'seed': 'one'}
    first = initialization.infer_initialization(logs, start, tmp_path, timeout=1, probe_cache=cache)
    assert first[0] is not None
    first[0].clear()
    first[1]['candidates'].clear()
    # A byte-identical frozen engine may live under a different batch directory.
    second = initialization.infer_initialization(logs, start, tmp_path / 'another-snapshot', timeout=1,
        probe_cache=ProbeCache(tmp_path, cache.identity))
    assert second == result()
    assert len(calls) == 1
    assert not (tmp_path / 'v2').exists()


@pytest.mark.parametrize('change', ['source', 'start', 'engine', 'environment', 'implementation'])
def test_result_cache_is_bound_to_all_inference_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str,
) -> None:
    calls: list[bool] = []
    def infer(*args: Any, **kwargs: Any) -> tuple[list[str], dict[str, Any]]:
        calls.append(True)
        return deepcopy(result())
    monkeypatch.setattr(initialization, '_infer_initialization', infer)
    logs, start = [{'t': 'header', 'seed': 'one'}], {'seed': 'one'}
    identity = {'engine': 'one', 'environment': 'one'}
    initialization.infer_initialization(logs, start, tmp_path, timeout=1,
                                       probe_cache=ProbeCache(tmp_path, identity))
    if change == 'source':
        logs.append({'t': 'event', 'seed': 'new'})
    elif change == 'start':
        start['seed'] = 'two'
    elif change in identity:
        identity[change] = 'two'
    else:
        monkeypatch.setattr('replay.runtime.COMPILER_VERSION', 'changed-semantics')
    initialization.infer_initialization(logs, start, tmp_path, timeout=1,
                                       probe_cache=ProbeCache(tmp_path, identity))
    assert len(calls) == 2


@pytest.mark.parametrize('fallback', ['opening_probe_fallback', 'neow_probe_fallback', 'exception'])
def test_transient_or_fallback_result_is_not_persisted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fallback: str,
) -> None:
    def infer(*args: Any, **kwargs: Any) -> tuple[list[str], dict[str, Any]]:
        if fallback == 'exception':
            raise RuntimeError('temporary failure')
        locked, evidence = result()
        evidence[fallback] = 'temporary failure'
        return locked, evidence
    monkeypatch.setattr(initialization, '_infer_initialization', infer)
    cache = ProbeCache(tmp_path / 'cache', {'engine': 'one'})
    for _ in range(2):
        if fallback == 'exception':
            with pytest.raises(RuntimeError, match='temporary'):
                initialization.infer_initialization([], {}, tmp_path, timeout=1, probe_cache=cache)
        else:
            initialization.infer_initialization([], {}, tmp_path, timeout=1, probe_cache=cache)
    assert not (tmp_path / 'cache').exists()


def test_result_cache_survives_compatible_source_edits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[bool] = []

    def infer(*args: Any, **kwargs: Any) -> tuple[list[str], dict[str, Any]]:
        calls.append(True)
        return deepcopy(result())

    monkeypatch.setattr(initialization, '_infer_initialization', infer)
    cache = ProbeCache(tmp_path, {'engine': 'one'})
    initialization.infer_initialization([], {}, tmp_path, timeout=1, probe_cache=cache)
    monkeypatch.setattr('replay.snapshot.file_hash', lambda path: 'compatible-source-edit')
    assert initialization.infer_initialization([], {}, tmp_path, timeout=1, probe_cache=cache) == result()
    assert len(calls) == 1
