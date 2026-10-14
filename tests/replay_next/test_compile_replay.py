"""Bundle input constraints and native loss remain public construction contracts."""
import gzip
import hashlib
import json
import os
from copy import deepcopy
from pathlib import Path

import pytest

from autospire.replay_next.compiler import compile_replay
from autospire.replay_next.verification import verify_program as replay_program


@pytest.mark.integration
def test_bundle_selection_preserves_source_card_identity(tmp_path):
    root = Path(__file__).resolve().parents[2]
    manifest = root / ".local/data/replay-regression-victories-v2/manifest.json"
    engine = os.environ.get("AUTOSPIRE_ENGINE")
    if not engine or not manifest.exists():
        pytest.skip("requires pinned sources and real engine")
    source = next(row for row in json.loads(manifest.read_text())["runs"]
                  if row["run_hash"] == "113856ac98d52e2d")
    rows = [json.loads(line) for line in gzip.decompress(Path(source["path"]).read_bytes()).splitlines()][:15]
    rows.append(dict(t="end", s=15, terminal_reason="left_run", floors=1,
                     hp=56, max_hp=70, final_deck=rows[13]["cards"],
                     final_relics=["RING_OF_THE_SNAKE", "SCROLL_BOXES"],
                     is_game_over=False, capture_status="complete"))
    path = tmp_path / "bundle.jsonl.gz"
    for mutation in (None, "duplicate_instance"):
        case = deepcopy(rows)
        if mutation == "known_instance":
            case[9]["cards"][0]["c"] = 1  # Already bound to an opening deck card.
        elif mutation == "duplicate_instance":
            case[9]["cards"][1]["c"] = case[9]["cards"][0]["c"]
        raw = b"\n".join(json.dumps(row).encode() for row in case) + b"\n"
        path.write_bytes(gzip.compress(raw))
        result = compile_replay(dict(source, path=str(path), sha256=hashlib.sha256(raw).hexdigest()),
                                Path(engine))
        if mutation is None:
            assert result["program"]["metadata"]["end"]["kind"] == "recording_exit", result.get("error")
            assert any(i.get("action") == "select_bundle" for i in result["program"]["instructions"])
        else:
            assert result["status"] == "failed", result.get("error")
            assert "bundle has no matching candidate" in result["error"] if mutation == "known_instance" \
                else "duplicate source card selection" in result["error"]


@pytest.mark.integration
def test_native_terminal_result_does_not_depend_on_recorded_outcome(tmp_path):
    """Terminal telemetry does not decide the native result."""
    root = Path(__file__).resolve().parents[2]
    manifest = Path(os.environ.get('AUTOSPIRE_REPLAY_MANIFEST',
                                  root / '.local/data/replays-v7/candidates-manifest.json'))
    engine = os.environ.get('AUTOSPIRE_ENGINE')
    if not engine or not manifest.exists():
        pytest.skip('requires v7 non-victory sources and real engine')
    source = next((row for row in json.loads(manifest.read_text())['runs']
                   if row['run_hash'] == '08ea1cfe6f179e79'), None)
    if source is None:
        pytest.skip('manifest does not contain the pinned loss source')
    logs = [json.loads(line) for line in gzip.decompress(Path(source['path']).read_bytes()).splitlines()]
    assert logs[-2]['t'] == 'combat_end' and logs[-2]['result'] == 'loss'
    result = compile_replay(source, Path(engine), search_limit=64)
    assert result['program']['metadata']['end']['kind'] == 'death', result.get('error')
    assert result['completed_combats'] == 3  # Native EndCombatInternal completes only successful fights.
    assert replay_program(result['program'], Path(engine))['digest'] == result['digest']
    for outcome in ['victory', 'unknown']:
        logs[-2]['result'] = outcome
        raw = b'\n'.join(json.dumps(row).encode() for row in logs) + b'\n'
        path = tmp_path / f'{outcome}.jsonl.gz'
        path.write_bytes(gzip.compress(raw))
        changed = compile_replay(dict(source, path=str(path), sha256=hashlib.sha256(raw).hexdigest()),
                                 Path(engine), search_limit=64)
        assert changed['native_result'] == result['native_result']
        assert changed['digest'] == result['digest']
