"""Native reloads must survive a fresh replay with no compiler-owned identities."""

import gzip
import hashlib
import json
import os
from copy import deepcopy
from pathlib import Path

import pytest

from autospire.replay_next import compiler
from autospire.replay_next.compiler import VerificationError, compile_replay
from autospire.replay_next.runtime import Executor, replay_program


@pytest.mark.integration
@pytest.mark.parametrize("run_hash", ["d879b0ff022125f4", "4ee455089e2ee6e2"])
def test_recorded_room_reload_replays_from_a_logical_bookmark(run_hash):
    root = Path(__file__).resolve().parents[2]
    manifest = root / ".local/data/replay-regression-victories-v1/manifest.json"
    engine = os.environ.get("AUTOSPIRE_ENGINE")
    if not engine or not manifest.exists():
        pytest.skip("requires pinned real sources and engine")
    source = next(row for row in json.loads(manifest.read_text())["runs"]
                  if row["run_hash"] == run_hash)
    result = compile_replay(source, Path(engine))
    assert result["completed_combats"] >= 1, result.get("error")
    program = result["program"]
    restores = [i for i in program["instructions"] if i["op"] == "restore"]
    assert restores, result.get("error")
    if run_hash == "4ee455089e2ee6e2":
        assert any(i["room"]["act"] == 2 for i in restores), result.get("error")
    assert program["end"]["at"]["index"] > restores[0]["at"]["index"]
    executor = Executor(Path(engine), program["start"])
    try:
        captures = []
        for instruction in program["instructions"]:
            if instruction["op"] == "capture":
                captures.append(instruction)
                room, mode = instruction["room"], instruction["mode"]
                assert executor.can_capture(room, mode)
                assert not executor.can_capture(dict(room, kind="ENCOUNTER.WRONG"), mode)
                assert not executor.can_capture(room, "reward" if mode == "room" else "room")
                with pytest.raises(ValueError, match="source room"):
                    executor.execute(dict(instruction, room=dict(room, floor=room["floor"] + 1)))
            executor.execute(instruction)
        replayed = deepcopy(executor.result())
        if program["start"]["replay_reconstruction"]:
            # Native reconstruction retains multiple bookmarks. Restoring an
            # earlier room must not admit a later bookmark from the discarded branch.
            assert len(captures) >= 2
            first, last = captures[0], captures[-1]
            restore = dict(op="restore", at=program["end"]["at"],
                           name=first["name"], room=first["room"])
            executor.execute(restore)
            records = executor.result()["records"]
            first_order = next(r["order"] for r in records
                               if r["kind"] == "capture" and r["name"] == first["name"])
            assert not any(r.get("supervised") for r in records[first_order:])
            with pytest.raises(ValueError, match="logical bookmark"):
                executor.execute(dict(restore, name=last["name"], room=last["room"]))
    finally:
        executor.close()
    assert replayed["digest"] == result["digest"]
    assert any(r.get("supervised") is False for r in replayed["records"])
    assert any(r.get("supervised") is True and r["at"]["attempt"] > 0
               for r in replayed["records"])
    wrong = deepcopy(program)
    next(i for i in wrong["instructions"] if i["op"] == "restore")["name"] = "missing"
    with pytest.raises(ValueError, match="logical bookmark"):
        replay_program(wrong, Path(engine))
    stale = deepcopy(program)
    next(i for i in stale["instructions"] if i["op"] == "restore")["at"]["attempt"] = 0
    with pytest.raises(ValueError, match="cross-attempt"):
        replay_program(stale, Path(engine))


@pytest.mark.integration
def test_multiple_reward_candidates_are_resolved_only_during_compilation():
    root = Path(__file__).resolve().parents[2]
    manifest = root / ".local/data/replay-regression-victories-v1/manifest.json"
    engine = os.environ.get("AUTOSPIRE_ENGINE")
    if not engine or not manifest.exists():
        pytest.skip("requires pinned real sources and engine")
    source = next(row for row in json.loads(manifest.read_text())["runs"]
                  if row["run_hash"] == "58c9c776ccbe86dc")
    result = compile_replay(source, Path(engine))
    assert result["completed_combats"] >= 1, result.get("error")
    assert result["search_attempts"] >= 2
    assert replay_program(result["program"], Path(engine))["digest"] == result["digest"]
    exhausted = compile_replay(source, Path(engine), search_limit=0)
    assert "budget_exhausted" in exhausted["error"]
    assert exhausted["completed_combats"] == 0


@pytest.mark.integration
def test_verification_failure_after_restore_cannot_publish_an_abandoned_boundary(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[2]
    manifest = root / ".local/data/replay-regression-victories-v1/manifest.json"
    engine = os.environ.get("AUTOSPIRE_ENGINE")
    if not engine or not manifest.exists():
        pytest.skip("requires pinned sources and real engine")
    source = next(row for row in json.loads(manifest.read_text())["runs"]
                  if row["run_hash"] == "6f7d841fbdf0bb23")
    rows = [json.loads(line) for line in gzip.decompress(Path(source["path"]).read_bytes()).splitlines()]
    # Replay the same recorded first fight twice, restoring its native entry
    # after the first victory. Only the second branch remains publishable.
    header = dict(rows[0], floor=2, starting_relics=["BURNING_BLOOD", "DOWSING_ROD"])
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
        action["guard"] = "0" * 64
        return replay_program(changed, engine, **kwargs)

    monkeypatch.setattr(compiler, "replay_program", conflicting_replay)
    with pytest.raises(VerificationError, match="action semantic binding mismatch"):
        compile_replay(dict(source, path=str(path), sha256=hashlib.sha256(raw).hexdigest()), Path(engine))
