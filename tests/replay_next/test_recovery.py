"""Source restores survive independent replay; rejected verification never publishes."""
import gzip
import hashlib
import json
import os
from copy import deepcopy
from pathlib import Path

import pytest

from autospire.replay_next import compiler
from autospire.replay_next.compiler import VerificationError, compile_replay
from autospire.replay_next.verification import verify_program


@pytest.mark.integration
@pytest.mark.parametrize('run_hash', ['d879b0ff022125f4', '4ee455089e2ee6e2'])
def test_recorded_room_reload_replays_from_a_logical_bookmark(run_hash):
    manifest = Path('.local/data/replay-regression-victories-v2/manifest.json')
    engine = os.environ.get('AUTOSPIRE_ENGINE')
    if not engine or not manifest.exists():
        pytest.skip('requires pinned sources and engine')
    source = next(r for r in json.loads(manifest.read_text())['runs'] if r['run_hash'] == run_hash)
    result = compile_replay(source, Path(engine), search_limit=64, reload_limit=40)
    program = result['program']
    assert any(i['op'] == 'restore' for i in program['instructions']), result['error']
    replayed = verify_program(program, Path(engine), expected_digest=result['digest'])
    assert any(r.get('abandoned') for r in replayed['records'])
    assert any(r['kind'] == 'action' and r['continuity'] > 0 for r in replayed['records'])
    wrong = deepcopy(program)
    next(i for i in wrong['instructions'] if i['op'] == 'restore')['name'] = 'missing'
    with pytest.raises(ValueError, match='missing or abandoned logical save'):
        verify_program(wrong, Path(engine))


@pytest.mark.integration
def test_verification_failure_after_restore_cannot_publish_an_abandoned_boundary(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[2]
    manifest = root / ".local/data/replay-regression-victories-v2/manifest.json"
    engine = os.environ.get("AUTOSPIRE_ENGINE")
    if not engine or not manifest.exists():
        pytest.skip("requires pinned sources and real engine")
    source = next(row for row in json.loads(manifest.read_text())["runs"]
                  if row["run_hash"] == "6f7d841fbdf0bb23")
    rows = [json.loads(line) for line in gzip.decompress(Path(source["path"]).read_bytes()).splitlines()]
    # Replay the same recorded first fight twice, restoring its native entry
    # after the first victory. Only the second branch remains publishable.
    header = dict(rows[0], floor=2, starting_deck=rows[10]['cards'],
                  starting_relics=["BURNING_BLOOD", "DOWSING_ROD"])
    case = deepcopy(rows[:137]) + [header] + deepcopy(rows[15:128])
    case.append(dict(t="end", terminal_reason="left_run", floors=2,
                     hp=64, max_hp=80, final_deck=rows[10]["cards"],
                     final_relics=header["starting_relics"],
                     is_game_over=False, capture_status="complete"))
    for index, row in enumerate(case):
        row["s"] = index
    raw = b"\n".join(json.dumps(row).encode() for row in case) + b"\n"
    path = tmp_path / "restore-after-victory.jsonl.gz"
    path.write_bytes(gzip.compress(raw))

    def conflicting_replay(program, engine, **kwargs):
        changed = deepcopy(program)
        restore = next(i for i, op in enumerate(changed["instructions"]) if op["op"] == "restore")
        action = next(op for op in changed["instructions"][restore + 1:] if op["op"] == "action")
        action["args"] = {"card_index": 999}
        return verify_program(changed, engine, **kwargs)

    monkeypatch.setattr(compiler, "verify_program", conflicting_replay)
    with pytest.raises(VerificationError, match="independent verification failed"):
        compile_replay(dict(source, path=str(path), sha256=hashlib.sha256(raw).hexdigest()), Path(engine), verify=True)
