"""Real subprocess boundaries for persistent worker ownership and deadlines."""

import json
import os
import sys

import pytest


def test_lane_reuses_worker_and_replaces_it_after_timeout(tmp_path):
    from autospire.replay_next.lane import WorkerLane

    worker = """
import json, os, sys, time
for line in sys.stdin:
    task = json.loads(line)
    if task['job_id'] == 'slow': time.sleep(30)
    print(json.dumps(dict(job_id=task['job_id'], job_path=task['job_path'], pid=os.getpid())), flush=True)
"""
    with WorkerLane([sys.executable, '-u', '-c', worker], dict(os.environ), tmp_path/'lane.log') as lane:
        first = lane.run(tmp_path/'a.json', 'a', timeout=2)
        second = lane.run(tmp_path/'b.json', 'b', timeout=2)
        assert first['pid'] == second['pid']
        with pytest.raises(TimeoutError):
            lane.run(tmp_path/'slow.json', 'slow', timeout=0.05)
        third = lane.run(tmp_path/'c.json', 'c', timeout=2)
        assert third['pid'] != first['pid']
        assert third['job_id'] == 'c'


@pytest.mark.parametrize('payload', [dict(job_id='old', job_path='wrong'), [], {'job_id': 'a'}])
def test_lane_rejects_foreign_or_partial_completion(tmp_path, payload):
    from autospire.replay_next.lane import WorkerLane

    worker = f"import sys; sys.stdin.readline(); print({json.dumps(json.dumps(payload))}, flush=True)"
    with WorkerLane([sys.executable, '-u', '-c', worker], dict(os.environ), tmp_path/'lane.log') as lane:
        with pytest.raises(ValueError, match='stale or foreign'):
            lane.run(tmp_path/'a.json', 'a', timeout=2)


@pytest.mark.integration
def test_real_lane_returns_owned_results_for_multiple_sources(tmp_path):
    from pathlib import Path

    from autospire.replay_next.artifacts import atomic_json, compile_identity, identities
    from autospire.replay_next.lane import WorkerLane

    configured = os.environ.get('AUTOSPIRE_ENGINE')
    root = Path(__file__).parents[2]
    frozen = root/'.local/data/replay/process-reuse-baseline-2026-10-16'
    if not configured or not frozen.exists():
        pytest.skip('requires native engine and frozen sources')
    manifest = json.loads((frozen/'inputs/screening-treasure-regression40-2026-10-16/run.json').read_text())
    source = next(row for m in manifest['inputs']['manifests'].values() for row in m['runs']
                  if row['run_hash'] == 'ab86d673b028db0f')
    versions = identities(Path(configured))
    options = dict(initialization='off', search_limit=0, time_budget=60, reload_limit=40,
                   session_reuse=True, verify=False)
    environment = dict(os.environ, PYTHONPATH=str(root/'src'))
    reports = []
    with WorkerLane([sys.executable, '-m', 'autospire.replay_next.worker', '--lane'],
                    environment, tmp_path/'lane.log') as lane:
        for index in range(2):
            path = tmp_path/str(index)/'job.json'
            task = str(index)
            atomic_json(path, dict(job_id=task, source=source, engine=configured, identities=versions,
                                  options=options, compile_key=compile_identity(source, versions, options)))
            response = lane.run(path, task, timeout=90)
            report = json.loads((path.parent/'result.json').read_text())
            assert report['job_id'] == response['job_id'] == task
            assert report['run_hash'] == source['run_hash']
            reports.append(report)
    assert reports[0]['worker_pid'] == reports[1]['worker_pid']
    assert reports[1]['process_reuse']['hits'] > reports[0]['process_reuse']['hits']


def test_cancelled_lane_never_starts_queued_work(tmp_path):
    from autospire.replay_next.lane import WorkerLane

    marker = tmp_path/'unexpected-launch'
    lane = WorkerLane([sys.executable, '-c', f'open({str(marker)!r}, "w").close()'],
                      dict(os.environ), tmp_path/'lane.log')
    lane.cancel()
    with pytest.raises(RuntimeError, match='cancelled'):
        lane.run(tmp_path/'queued.json', 'queued', timeout=2)
    assert not marker.exists()


@pytest.mark.parametrize('fault,kind', [('engine', 'infrastructure'), ('digest', 'nondeterminism')])
def test_verification_worker_preserves_build_statistics_on_failure(tmp_path, monkeypatch, fault, kind):
    from pathlib import Path

    from autospire.game.engine import EngineError
    from autospire.replay_next import verification, worker
    from autospire.replay_next.artifacts import atomic_json, make_package

    versions = dict(compiler='build', engine='native')
    program = json.loads((Path(__file__).parents[1]/'fixtures/replay/ir-v5-nested.json').read_text())
    program['metadata'] = dict(end=dict(kind='prefix', at={'index': 42}))
    result = dict(program=program, validation=dict(structure=True, native_actions=True,
        independent_replay=False), operation_completed=True, digest='expected', actions=17,
        completed_combats=2, native_result=None, external_actions=16, automatic_actions=1,
        status='executed_prefix', error='source_eof', failure_at={'index': 42}, failure_kind=None,
        search_attempts=3, search_backtracks=1, timings=dict(compile=12, verification=0))
    candidate = tmp_path/'candidate.json'
    atomic_json(candidate, make_package(result, versions, 'key'))
    job = tmp_path/'verify'/'job.json'
    atomic_json(job, dict(job_id='owned', operation='verify', source={'run_hash': 'source'},
        candidate=str(candidate), engine=str(tmp_path), identities=versions,
        compile_key='key', options={}))
    monkeypatch.setattr(worker, 'identities', lambda _: versions)
    def fail(*args, **kwargs):
        if fault == 'engine':
            raise EngineError('engine exited')
        raise verification.ReplayMismatch('digest changed')
    monkeypatch.setattr(verification, 'verify_program', fail)
    assert worker.execute_job(job) == 0
    row = json.loads((job.parent/'result.json').read_text())
    assert row['failure_kind'] == kind
    assert row['verification_status'] == 'failed'
    assert (row['actions'], row['search_attempts'], row['compile_seconds']) == (17, 3, 12)
    assert row['coverage'] == {'index': 42}
    assert not (job.parent/'package.json').exists()
