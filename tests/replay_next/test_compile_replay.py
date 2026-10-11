"""Real source compilation and independent playback are the acceptance seam."""

import gzip
import hashlib
import json
import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest
from jsonschema import ValidationError

from autospire.replay_next.compiler import compile_replay
from autospire.replay_next.runtime import replay_program


@pytest.mark.integration
def test_victory_source_compiles_and_replays_independently(tmp_path):
    root = Path(__file__).resolve().parents[2]
    manifest = root / ".local/data/replay-regression-victories-v1/manifest.json"
    engine = os.environ.get("AUTOSPIRE_ENGINE")
    if not engine or not manifest.exists():
        pytest.skip("requires the pinned replay cohort and real engine")
    source = next(row for row in json.loads(manifest.read_text())["runs"]
                  if row["run_hash"] == "6f7d841fbdf0bb23")
    result = compile_replay(source, Path(engine))
    assert result["completed_combats"] == 18, result.get("error")
    program = result["program"]
    assert program["end"]["kind"] == "victory", result.get("error")
    assert {2, 3} <= {i["expected"]["act"] for i in program["instructions"]
                      if i["op"] == "checkpoint"}, result.get("error")
    # No source path is a playback dependency. The new process resolves its own refs.
    assert "path" not in program["source"]
    assert {"buy_card", "select_card_reward", "use_potion", "discard_potion"} <= {
        instruction.get("action") for instruction in program["instructions"]
    }
    replayed = replay_program(program, Path(engine))
    assert replayed["completed_combats"] == result["completed_combats"]
    assert replayed["digest"] == result["digest"]
    assert replayed["actions"] > 3
    ir = tmp_path / "program.json"
    ir.write_text(json.dumps(program))
    # A separate Python/native process, outside the source tree. Loading the old
    # execution core or reading gzip sources is prohibited at this acceptance seam.
    script = '''
import gzip, importlib.abc, json, sys
from pathlib import Path
class NoOldCore(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith("autospire.replay.execution"):
            raise AssertionError("old execution core imported")
sys.meta_path.insert(0, NoOldCore())
def forbidden(*args, **kwargs):
    raise AssertionError("raw source accessed")
gzip.open = gzip.decompress = forbidden
from autospire.replay_next.runtime import replay_program
r = replay_program(json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2]))
print(r["digest"])
'''
    child = subprocess.run([sys.executable, "-c", script, str(ir), engine], cwd=tmp_path,
                           capture_output=True, text=True, timeout=60, check=True)
    assert child.stdout.strip() == result["digest"]

    malformed = deepcopy(program)
    malformed["instructions"][0]["checkpoint_id"] = "compiler-process-only"
    with pytest.raises(ValidationError):
        replay_program(malformed, Path(engine))
    mismatch = deepcopy(program)
    mismatch["instructions"][-1]["expected"]["hp"] = -100
    with pytest.raises(ValueError, match="source checkpoint mismatch"):
        replay_program(mismatch, Path(engine))
    illegal = deepcopy(program)
    illegal["instructions"][0]["args"]["option_index"] = 999
    with pytest.raises(ValueError, match="illegal"):
        replay_program(illegal, Path(engine))
    terminal = deepcopy(program)
    terminal["end"]["kind"] = "death"
    with pytest.raises(ValueError, match="terminal claim"):
        replay_program(terminal, Path(engine))

    rows = [json.loads(line) for line in gzip.decompress(Path(source["path"]).read_bytes()).splitlines()]
    # Cosmetic ending recognition must not hide an intervening gameplay effect.
    branched = rows[:-2] + [dict(t="gold", s=3680, floor=48, act=3, gold=999)] + rows[-2:]
    raw = b"\n".join(json.dumps(row).encode() for row in branched) + b"\n"
    changed = tmp_path / "changed.jsonl.gz"
    changed.write_bytes(gzip.compress(raw))
    rejected = compile_replay(dict(source, path=str(changed), sha256=hashlib.sha256(raw).hexdigest()),
                              Path(engine))
    assert rejected["program"]["end"]["kind"] == "prefix"
    assert "event option binding" in rejected["error"]
    rows[127]["hp"] += 1  # Recorded post-combat healing, independent of native output.
    raw = b"\n".join(json.dumps(row).encode() for row in rows) + b"\n"
    changed.write_bytes(gzip.compress(raw))
    rejected = compile_replay(dict(source, path=str(changed), sha256=hashlib.sha256(raw).hexdigest()),
                              Path(engine))
    assert rejected["completed_combats"] == 0
    assert "source checkpoint mismatch: hp" in rejected["error"]
    rows[127]["hp"] -= 1
    excerpt = rows[:128] + [dict(t="end", s=128, terminal_reason="left_run", floors=2,
                                is_game_over=False, hp=64, max_hp=80,
                                final_deck=rows[10]["cards"],
                                final_relics=["BURNING_BLOOD", "DOWSING_ROD"],
                                capture_status="complete")]
    raw = b"\n".join(json.dumps(row).encode() for row in excerpt) + b"\n"
    changed.write_bytes(gzip.compress(raw))
    exited = compile_replay(dict(source, path=str(changed), sha256=hashlib.sha256(raw).hexdigest()),
                            Path(engine))
    assert exited["program"]["end"]["kind"] == "recording_exit"
    assert exited["program"]["source"]["win_label"] == 1


@pytest.mark.integration
@pytest.mark.parametrize("mutation", ["relic", "combat_id", "attempt_id"])
def test_combat_boundary_rejects_conflicting_source_evidence(tmp_path, mutation):
    root = Path(__file__).resolve().parents[2]
    manifest = root / ".local/data/replay-regression-victories-v1/manifest.json"
    engine = os.environ.get("AUTOSPIRE_ENGINE")
    if not engine or not manifest.exists():
        pytest.skip("requires pinned sources and real engine")
    source = next(row for row in json.loads(manifest.read_text())["runs"]
                  if row["run_hash"] == "6f7d841fbdf0bb23")
    rows = [json.loads(line) for line in gzip.decompress(Path(source["path"]).read_bytes()).splitlines()]
    if mutation == "relic":
        rows[8]["id"] = "ANCHOR"
    else:
        rows[126][mutation] = "1.2:OTHER_COMBAT" if mutation == "combat_id" else 99
    raw = b"\n".join(json.dumps(row).encode() for row in rows) + b"\n"
    changed = tmp_path / "conflict.jsonl.gz"
    changed.write_bytes(gzip.compress(raw))
    result = compile_replay(dict(source, path=str(changed), sha256=hashlib.sha256(raw).hexdigest()),
                            Path(engine))
    assert result["completed_combats"] == 0, result.get("error")
    assert "relics" in result["error"] if mutation == "relic" else "combat identity" in result["error"]


@pytest.mark.integration
@pytest.mark.parametrize("run_hash", ["0aa62f9982a27412", "131b42cfb6735c36", "414733154b599551",
                                     "4347c05e2a021ef8", "ff865c381e668d75", "3525385eadf486e6",
                                     "7a05e01fa30acc3b", "180869490c79cd53", "66c7366659fe2104",
                                     "efaf44acaa9206fd", "c323ab6941984e44"])
def test_representative_sources_reach_a_verified_boundary(run_hash, tmp_path):
    root = Path(__file__).resolve().parents[2]
    manifest = root / ".local/data/replay-regression-victories-v1/manifest.json"
    engine = os.environ.get("AUTOSPIRE_ENGINE")
    if not engine or not manifest.exists():
        pytest.skip("requires pinned sources and real engine")
    source = next(row for row in json.loads(manifest.read_text())["runs"]
                  if row["run_hash"] == run_hash)
    if run_hash == "0aa62f9982a27412":
        # Isolate the nested relic selection at its complete room boundary;
        # this source has a separate, unresolved later combat divergence.
        rows = [json.loads(line) for line in gzip.decompress(
            Path(source["path"]).read_bytes()).splitlines()][:25]
        rows.append(dict(t="end", s=25, terminal_reason="left_run", floors=1,
                         is_game_over=False, hp=60, max_hp=75,
                         final_deck=rows[22]["cards"],
                         final_relics=["DIVINE_RIGHT"] + [r["id"] for r in rows if r["t"] == "relic"],
                         capture_status="complete"))
        raw = b"\n".join(json.dumps(row).encode() for row in rows) + b"\n"
        excerpt = tmp_path / "nested-relic.jsonl.gz"
        excerpt.write_bytes(gzip.compress(raw))
        source = dict(source, path=str(excerpt), sha256=hashlib.sha256(raw).hexdigest())
    result = compile_replay(source, Path(engine))
    if run_hash == "0aa62f9982a27412":
        assert result.get("program", {}).get("end", {}).get("kind") == "recording_exit", result.get("error")
        assert any(i.get("action") == "select_cards" and i["at"]["sequence"] == 17
                   for i in result["program"]["instructions"])
    else:
        assert result["completed_combats"] >= 1, result.get("error")
    if run_hash == "131b42cfb6735c36":
        assert result["completed_combats"] >= 7, result.get("error")
        assert result["failure_at"]["sequence"] > 1598, result.get("error")
        assert any(i.get("action") == "buy_relic" and i["at"]["sequence"] == 969
                   for i in result["program"]["instructions"]), result.get("error")
        rows = [json.loads(line) for line in gzip.decompress(
            Path(source["path"]).read_bytes()).splitlines()]
        rows[1596]["gold"] = 999  # Neither native gold reward has this amount.
        raw = b"\n".join(json.dumps(row).encode() for row in rows) + b"\n"
        changed = tmp_path / "gold-conflict.jsonl.gz"
        changed.write_bytes(gzip.compress(raw))
        rejected = compile_replay(dict(source, path=str(changed), sha256=hashlib.sha256(raw).hexdigest()),
                                  Path(engine))
        assert rejected["completed_combats"] == 7
        assert "gold_reward has no matching candidate" in rejected["error"]
        rows[1596]["gold"] = 9
        rows[1659]["potion_index"] = 999  # Explicit slot evidence cannot be ignored.
        raw = b"\n".join(json.dumps(row).encode() for row in rows) + b"\n"
        changed.write_bytes(gzip.compress(raw))
        rejected = compile_replay(dict(source, path=str(changed), sha256=hashlib.sha256(raw).hexdigest()),
                                  Path(engine))
        assert rejected["failure_at"]["sequence"] == 1659
        assert "potion has no matching candidate" in rejected["error"]
    if run_hash == "414733154b599551":
        assert result["completed_combats"] >= 14, result.get("error")
        assert any(i.get("action") == "select_cards" and i["at"]["sequence"] == 330
                   for i in result["program"]["instructions"]), result.get("error")
        # A forged spawn must not overwrite the existing opening enemy binding.
        rows = [json.loads(line) for line in gzip.decompress(
            Path(source["path"]).read_bytes()).splitlines()]
        rows[724]["cid"] = 65  # Already belongs to PHROG_PARASITE in this combat.
        raw = b"\n".join(json.dumps(row).encode() for row in rows) + b"\n"
        changed = tmp_path / "spawn-conflict.jsonl.gz"
        changed.write_bytes(gzip.compress(raw))
        rejected = compile_replay(dict(source, path=str(changed), sha256=hashlib.sha256(raw).hexdigest()),
                                  Path(engine))
        assert rejected["completed_combats"] == 6
        assert "spawned source enemy identity mismatch" in rejected["error"]
    if run_hash == "180869490c79cd53":
        assert result["completed_combats"] >= 4, result.get("error")
    if run_hash == "66c7366659fe2104":
        assert result["completed_combats"] >= 4, result.get("error")
    if run_hash == "4347c05e2a021ef8":
        assert result["completed_combats"] >= 4, result.get("error")
    if run_hash == "3525385eadf486e6":
        assert result["completed_combats"] >= 11, result.get("error")
    if run_hash == "7a05e01fa30acc3b":
        assert result["completed_combats"] >= 8, result.get("error")
        # A decline cannot acknowledge a different source decision.
        rows = [json.loads(line) for line in gzip.decompress(
            Path(source["path"]).read_bytes()).splitlines()]
        rows[942]["decision_id"] = 999
        raw = b"\n".join(json.dumps(row).encode() for row in rows) + b"\n"
        changed = tmp_path / "decline-conflict.jsonl.gz"
        changed.write_bytes(gzip.compress(raw))
        rejected = compile_replay(dict(source, path=str(changed), sha256=hashlib.sha256(raw).hexdigest()),
                                  Path(engine))
        assert rejected["completed_combats"] == 7
        assert "unsupported outcome: decline" in rejected["error"]
    if run_hash == "efaf44acaa9206fd":
        assert result["completed_combats"] >= 4, result.get("error")
    if run_hash == "c323ab6941984e44":
        # A later non-repeatable native event must not discard the earlier,
        # independently replayable source boundaries.
        assert result["completed_combats"] >= 6, result.get("error")
        assert result["validation"]["independent_replay"]
        if result["error"].startswith("independent verification stopped"):
            assert result["program"]["end"]["kind"] == "prefix"
            assert result["program"]["end"]["at"]["index"] < result["failure_at"]["index"]


@pytest.mark.integration
def test_bundle_selection_preserves_source_card_identity(tmp_path):
    root = Path(__file__).resolve().parents[2]
    manifest = root / ".local/data/replay-regression-victories-v1/manifest.json"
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
    for mutation in (None, "known_instance", "duplicate_instance"):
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
            assert result["program"]["end"]["kind"] == "recording_exit", result.get("error")
            assert any(i.get("action") == "select_bundle" for i in result["program"]["instructions"])
        else:
            assert result["status"] == "failed", result.get("error")
            assert "bundle has no matching candidate" in result["error"] if mutation == "known_instance" \
                else "duplicate source card selection" in result["error"]
