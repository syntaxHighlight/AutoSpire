"""Success frequency is a frozen ordering hint, never an eligibility rule."""
import json
from pathlib import Path

from autospire.replay_next.artifacts import PACKAGE_FORMAT
from autospire.replay_next.heuristics import discover_successes, load_successes, rank_candidates
from autospire.replay_next.verification import digest


def test_frequency_preserves_candidates_excludes_self_and_deduplicates():
    candidates = [('IRONCLAD2_EPOCH',), ('IRONCLAD5_EPOCH',), ('IRONCLAD7_EPOCH',)]
    def success(source, locked, character='IRONCLAD'):
        return dict(source_sha256=source, character=character, locked_epochs=locked)
    history = [success('self', candidates[0]), success('a', candidates[1]),
               success('a', candidates[1]), success('b', candidates[2]),
               success('c', candidates[2]), success('d', candidates[0], 'DEFECT')]
    ranked = rank_candidates(candidates, history, character='Ironclad', source_sha256='self', domain='card')
    assert ranked == [candidates[2], candidates[1], candidates[0]]
    assert set(ranked) == set(candidates)
    assert rank_candidates(candidates, [], character='Ironclad', source_sha256='self', domain='card') == candidates
    assert rank_candidates(candidates, list(reversed(history)), character='Ironclad',
                           source_sha256='self', domain='card') == ranked


def test_history_requires_executed_complete_same_engine_and_unique_sources(tmp_path):
    fixture = Path(__file__).parents[1] / 'fixtures/replay/ir-v5-nested.json'
    rows = []
    for index, (source, engine, status) in enumerate([
            ('a', 'current', 'executed_complete'), ('a', 'current', 'verified_complete'),
            ('b', 'other', 'verified_complete'), ('c', 'current', 'verified_prefix')]):
        program = json.loads(fixture.read_text())
        program['start']['replay_locked_epochs'] = ['IRONCLAD5_EPOCH']
        program.setdefault('metadata', {}).update(source=dict(sha256=source), initialization=dict(origin='inferred'))
        identity = dict(engine=engine)
        package = dict(format=PACKAGE_FORMAT, program=program, ir_sha256=digest(program),
                       compilation=dict(status=status), verification=dict(identity=identity,
                       key=digest(dict(ir=digest(program), verification=identity)),
                       guarantees=dict(structure=True, native_actions=True, independent_replay=status.startswith('verified_'))))
        path = tmp_path / f'{index}.json'
        path.write_text(json.dumps(package))
        rows.append(dict(compile_status='complete', verification_status='passed' if status.startswith('verified_') else 'not_run', package=str(path)))
    (tmp_path / 'status.json').write_text(json.dumps(dict(rows=rows)))
    successes = load_successes(tmp_path, 'current')
    assert len(successes) == 1
    assert successes[0]['source_sha256'] == 'a'

    sibling = tmp_path / 'sibling'
    sibling.mkdir()
    (sibling / 'status.json').write_text(json.dumps(dict(rows=rows)))
    duplicate = tmp_path / 'duplicate'
    duplicate.mkdir()
    (duplicate / 'status.json').write_text(json.dumps(dict(rows=rows)))
    stale = tmp_path / 'stale'
    stale.mkdir()
    (stale / 'status.json').write_text('broken json')
    assert discover_successes(tmp_path, 'current') == successes
