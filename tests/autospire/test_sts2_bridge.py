"""Cross-language bridge tests (frozen real public JSON CI parity + local dotnet Headless/LiveMod)."""

from __future__ import annotations

import copy
import json
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Any

import pytest

from autospire.cli.play import LivePlayController, make_play_server, score_public_frame
from autospire.config import ModelConfig
from autospire.engine.native import load_native_extension
from autospire.engine.training_vocabulary import InstalledVocabulary
from autospire.torch_model.recipe_runtime import sampling_policy

ROOT = Path(__file__).resolve().parents[2]
FORK = ROOT / "vendor/spire-sim"
BRIDGE_DLL = ROOT / "tools/sts2-bridge/src/Sts2Bridge.Headless/bin/Release/net9.0/Sts2Bridge.Headless.dll"
TESTS_DLL = ROOT / "tools/sts2-bridge/src/Sts2Bridge.Tests/bin/Release/net9.0/Sts2Bridge.Tests.dll"
STS2_DLL = ROOT / "tools/sts2-bridge/lib/sts2.dll"
MOD_MANIFEST = ROOT / "tools/sts2-bridge/src/Sts2Bridge.LiveMod/mod_manifest.json"
FROZEN_FIXTURE = Path(__file__).resolve().parent / "fixtures/bridge_public_states.json"

_HAS_BRIDGE = shutil.which("dotnet") is not None and STS2_DLL.is_file() and BRIDGE_DLL.is_file()
_HAS_BRIDGE_TESTS = shutil.which("dotnet") is not None and STS2_DLL.is_file() and TESTS_DLL.is_file()


def _visible_section_counts(frame: Any, sec_by_id: dict[int, str], depth: int = 0) -> dict[str, int]:
    actor = frame.scene(depth).actor
    row_to_sec: list[str] = []
    for sec_id, count in frame.sections_raw():
        row_to_sec.extend([sec_by_id[sec_id]] * count)
    inputs = actor.inputs.tolist() if actor.inputs is not None else range(frame.row_count)
    outputs = actor.outputs.tolist() if actor.outputs is not None else range(len(inputs))
    counts: dict[str, int] = {}
    for row in outputs:
        name = row_to_sec[inputs[row]]
        counts[name] = counts.get(name, 0) + 1
    return counts


def test_live_mod_manifest_schema() -> None:
    manifest = json.loads(MOD_MANIFEST.read_text(encoding="utf-8"))
    assert manifest["has_dll"] is True
    assert manifest["has_pck"] is False
    assert manifest["affects_gameplay"] is False
    assert "assembly" not in manifest


def test_frozen_public_bridge_fixture_layout_card_groups_operands_and_adjacent_decisions() -> None:
    """Ordinary CI cross-language test on frozen real public JSON (no private/critic columns)."""
    bundle = json.loads(FROZEN_FIXTURE.read_text(encoding="utf-8"))
    map_state = bundle["map_decision"]
    combat_state = bundle["combat_decision"]
    next_combat_state = bundle["combat_next_decision"]

    # Fixture must contain strictly public information (no critic/private columns).
    for state in (map_state, combat_state, next_combat_state):
        assert "critic" not in state
        assert "private" not in state
        assert state["paused"] is False
        assert state["pause_reason"] is None

    ext = load_native_extension(FORK)
    vocab = InstalledVocabulary.load(ext, ROOT, FORK)
    meta = json.loads(ext.schema_metadata())
    sec_by_id = {i: name for i, name in enumerate(meta["sections"])}
    role_by_id = {i: name for i, name in enumerate(meta["roles"])}
    op_by_id = {i: name for i, name in enumerate(meta["operations"])}

    # 1. Non-combat map decision: phase=map, map_node uses floor/content_id, travel operands resolved.
    assert map_state["phase"] == "map"
    assert map_state["in_combat"] is False
    map_nodes = map_state["map"]["entities"]
    assert len(map_nodes) > 0
    assert all("floor" in node and "row" not in node and "content_id" in node for node in map_nodes)
    assert all(c["kind"] == "MOVE_TO_NODE" and c["source_ref"].startswith("map:") for c in map_state["candidates"])

    map_frame = ext.encode_public_frame(vocab._raw, json.dumps(map_state))
    assert map_frame.in_combat == 0
    assert map_frame.has_critic is False
    map_sections = dict((sec_by_id[s], n) for s, n in map_frame.sections_raw())
    assert "combat" not in map_sections
    assert map_sections["effects"] > 0
    assert map_sections["deck"] == 3  # 10 Ironclad starter cards folded into Strike/Defend/Bash
    map_visible = _visible_section_counts(map_frame, sec_by_id)
    assert map_visible["player"] == 1
    assert map_visible["deck"] == 3
    assert map_visible["map_nodes"] == len(map_nodes)

    for idx, cand in enumerate(map_state["candidates"]):
        op_id, operands = map_frame.action_record(idx)
        assert op_by_id[op_id] == "travel"
        roles = [(role_by_id[r], scalar, val) for r, scalar, val in operands]
        assert [r for r, _, _ in roles] == ["map_node", "row", "col"]
        assert roles[1] == ("row", 1, cand["coord"][1])
        assert roles[2] == ("col", 1, cand["coord"][0])

    # 2. Combat decision: deck/map hidden, five draw cards grouped as Strike, Defend and Bash,
    #    intent uses 'intent' + damage/hits/total_damage, effects folded, strict action operands.
    assert combat_state["phase"] == "combat"
    assert combat_state["in_combat"] is True
    intents = [e for e in combat_state["entities"] if e["entity_type"] == "intent"]
    assert len(intents) > 0
    assert all("intent" in it and "intent_type" not in it for it in intents)
    assert any(it["intent"] == "Attack" and it.get("damage", 0) > 0 and it.get("hits", 0) >= 1 for it in intents)

    combat_frame = ext.encode_public_frame(vocab._raw, json.dumps(combat_state))
    assert combat_frame.in_combat == 1
    assert combat_frame.has_critic is False
    combat_sections = dict((sec_by_id[s], n) for s, n in combat_frame.sections_raw())
    assert combat_sections["combat"] == 1
    assert combat_sections["effects"] > 0
    combat_visible = _visible_section_counts(combat_frame, sec_by_id)
    assert "deck" not in combat_visible
    assert "map_nodes" not in combat_visible
    assert combat_visible == {"player": 1, "combat": 1, "relics": 1, "enemies": 1, "hand": 5, "draw_pile": 3}
    assert combat_frame.scene(0).actor.fold_count > 0

    for idx, cand in enumerate(combat_state["candidates"]):
        op_id, operands = combat_frame.action_record(idx)
        roles = [role_by_id[r] for r, _, _ in operands]
        if cand["kind"] == "END_TURN":
            assert op_by_id[op_id] == "end_turn"
            assert roles == []
        else:
            assert op_by_id[op_id] == "play_card"
            if cand.get("target_ref"):
                assert roles == ["source", "target"]
            else:
                assert roles == ["source"]

    # 3. Playing Defend moves one hand card to a new discard group, separate from the draw pile.
    next_frame = ext.encode_public_frame(vocab._raw, json.dumps(next_combat_state))
    assert next_frame.in_combat == 1
    assert next_frame.has_critic is False
    next_visible = _visible_section_counts(next_frame, sec_by_id)
    assert next_visible == {**combat_visible, "hand": 4, "discard_pile": 1}
    assert next_frame.operation_count == combat_frame.operation_count - 1

    # End-to-end real SamplingPolicy scoring on all three frames.
    model_cfg = ModelConfig.from_json({"width": 32, "heads": 2, "sceneLayers": "[A-B]", "precision": "float32"})
    model = sampling_policy(vocab.table_size, model_cfg)
    model.eval()
    for state, frame in ((map_state, map_frame), (combat_state, combat_frame), (next_combat_state, next_frame)):
        logits, value = score_public_frame(model, frame, state["progress"]["character"], ext=ext)
        assert len(logits) == len(state["candidates"])
        assert value is None
        assert all(abs(x) < 1e6 for x in logits)


def test_encode_public_frame_rejects_invalid_references_and_stale_aliases() -> None:
    bundle = json.loads(FROZEN_FIXTURE.read_text(encoding="utf-8"))
    map_state = bundle["map_decision"]
    combat_state = bundle["combat_decision"]
    ext = load_native_extension(FORK)
    vocab = InstalledVocabulary.load(ext, ROOT, FORK)

    targeted_idx = next(i for i, c in enumerate(combat_state["candidates"]) if c.get("target_ref"))

    # 1. Dangling target_ref must be rejected (never silently dropped)
    bad_target = copy.deepcopy(combat_state)
    bad_target["candidates"][targeted_idx]["target_ref"] = "enemy:99"
    with pytest.raises(ValueError, match="Unresolved public reference enemy:99"):
        ext.encode_public_frame(vocab._raw, json.dumps(bad_target))

    # 2. Dangling source_ref must be rejected
    bad_source = copy.deepcopy(combat_state)
    bad_source["candidates"][targeted_idx]["source_ref"] = "hand:99"
    with pytest.raises(ValueError, match="Unresolved public reference hand:99"):
        ext.encode_public_frame(vocab._raw, json.dumps(bad_source))

    # 3. Missing required target_ref on AnyEnemy PLAY_CARD must be rejected
    missing_target = copy.deepcopy(combat_state)
    missing_target["candidates"][targeted_idx]["target_ref"] = None
    with pytest.raises(ValueError, match="requires one enemy target"):
        ext.encode_public_frame(vocab._raw, json.dumps(missing_target))

    # 4. Dangling relation reference must be rejected
    bad_rel = copy.deepcopy(combat_state)
    bad_rel["relations"].append(["enemy:0", "intent:missing:0", "intent"])
    with pytest.raises(ValueError, match="Unresolved public reference intent:missing:0"):
        ext.encode_public_frame(vocab._raw, json.dumps(bad_rel))

    # 5. Stale lowercase verb alias must be rejected
    stale_verb = copy.deepcopy(combat_state)
    stale_verb["candidates"][targeted_idx]["kind"] = "play_card"
    with pytest.raises(ValueError, match="Unknown training verb play_card"):
        ext.encode_public_frame(vocab._raw, json.dumps(stale_verb))

    # 6. Stale card_ref alias without source_ref must be rejected
    stale_card_ref = copy.deepcopy(combat_state)
    stale_card_ref["candidates"][targeted_idx]["card_ref"] = stale_card_ref["candidates"][targeted_idx].pop("source_ref")
    with pytest.raises(ValueError, match="Invalid source count for PLAY_CARD"):
        ext.encode_public_frame(vocab._raw, json.dumps(stale_card_ref))

    # 7. Stale map_node_ref alias without source_ref must be rejected
    stale_map_ref = copy.deepcopy(map_state)
    stale_map_ref["candidates"][0]["map_node_ref"] = stale_map_ref["candidates"][0].pop("source_ref")
    with pytest.raises(ValueError, match="Invalid source count for MOVE_TO_NODE"):
        ext.encode_public_frame(vocab._raw, json.dumps(stale_map_ref))

    # 8. Stale 'row' instead of 'floor' on map_node must be rejected
    stale_row_field = copy.deepcopy(map_state)
    for node in stale_row_field["map"]["entities"]:
        node["row"] = node.pop("floor")
    with pytest.raises(ValueError, match="Missing travel floor"):
        ext.encode_public_frame(vocab._raw, json.dumps(stale_row_field))

    # 9. Stale 'pile' instead of 'zone' on deck card must be rejected
    stale_pile = copy.deepcopy(map_state)
    stale_pile["deck"][0]["pile"] = stale_pile["deck"][0].pop("zone")
    with pytest.raises(ValueError, match="resolved to section 'cards'"):
        ext.encode_public_frame(vocab._raw, json.dumps(stale_pile))

    # 10. Mismatched MOVE_TO_NODE coord vs map_node entity must be rejected
    bad_coord = copy.deepcopy(map_state)
    bad_coord["candidates"][0]["coord"] = [99, 99]
    with pytest.raises(ValueError, match="mismatches map_node"):
        ext.encode_public_frame(vocab._raw, json.dumps(bad_coord))

    # 11. Attack card (AnyEnemy) pointing enemy target at player must be rejected (#26)
    attack_at_player = copy.deepcopy(combat_state)
    attack_at_player["candidates"][targeted_idx]["target_ref"] = "player"
    with pytest.raises(ValueError, match="requires enemy target"):
        ext.encode_public_frame(vocab._raw, json.dumps(attack_at_player))

    # 12. PLAY_CARD with source_ref pointing at player (and no target) must be rejected (#26)
    player_as_card = copy.deepcopy(combat_state)
    player_as_card["candidates"][targeted_idx]["source_ref"] = "player"
    player_as_card["candidates"][targeted_idx]["target_ref"] = None
    with pytest.raises(ValueError, match="must have entity_type 'card'"):
        ext.encode_public_frame(vocab._raw, json.dumps(player_as_card))

    # 13. PLAY_CARD referencing a card outside the hand zone (e.g. draw pile) must be rejected (#26)
    draw_card_ref = next(
        e["ref"] for e in combat_state["entities"]
        if e.get("entity_type") == "card" and e.get("zone") == "draw_pile"
    )
    play_from_draw = copy.deepcopy(combat_state)
    play_from_draw["candidates"][targeted_idx]["source_ref"] = draw_card_ref
    with pytest.raises(ValueError, match="must be in zone 'hand'"):
        ext.encode_public_frame(vocab._raw, json.dumps(play_from_draw))

    # 14. END_TURN / MOVE_TO_NODE carrying spurious targets or wrong source type must be rejected (#26)
    end_turn_idx = next(i for i, c in enumerate(combat_state["candidates"]) if c["kind"] == "END_TURN")
    end_with_target = copy.deepcopy(combat_state)
    end_with_target["candidates"][end_turn_idx]["target_ref"] = "enemy:0"
    with pytest.raises(ValueError, match="END_TURN does not accept a target"):
        ext.encode_public_frame(vocab._raw, json.dumps(end_with_target))

    bad_move_src = copy.deepcopy(map_state)
    bad_move_src["candidates"][0]["source_ref"] = "player"
    with pytest.raises(ValueError, match="Missing travel col"):
        ext.encode_public_frame(vocab._raw, json.dumps(bad_move_src))

    # 15. Valid self-targeted and untargeted actions must remain accepted (#26)
    untargeted_idx = next(
        i for i, c in enumerate(combat_state["candidates"])
        if c["kind"] == "PLAY_CARD" and not c.get("target_ref")
    )
    self_targeted = copy.deepcopy(combat_state)
    untargeted_src = self_targeted["candidates"][untargeted_idx]["source_ref"]
    for ent in self_targeted["entities"]:
        if ent.get("ref") == untargeted_src:
            ent["target_type"] = "Self"
    # Self card with no target -> valid
    frame_untargeted = ext.encode_public_frame(vocab._raw, json.dumps(self_targeted))
    assert frame_untargeted.operation_count == len(self_targeted["candidates"])
    # Self card with explicit self target ("player") -> valid
    self_targeted["candidates"][untargeted_idx]["target_ref"] = "player"
    frame_self_ref = ext.encode_public_frame(vocab._raw, json.dumps(self_targeted))
    assert frame_self_ref.operation_count == len(self_targeted["candidates"])
    # Self card pointing at an enemy -> rejected
    self_targeted["candidates"][untargeted_idx]["target_ref"] = "enemy:0"
    with pytest.raises(ValueError, match="only allows player target"):
        ext.encode_public_frame(vocab._raw, json.dumps(self_targeted))


def test_encode_public_frame_supports_new_zero_token_public_inputs() -> None:
    """Verify Bridge JSON parity for map_summary lookahead, seen_elite_this_act, and 3-turn previous_intent."""
    bundle = json.loads(FROZEN_FIXTURE.read_text(encoding="utf-8"))
    map_state = copy.deepcopy(bundle["map_decision"])
    combat_state = copy.deepcopy(bundle["combat_decision"])
    ext = load_native_extension(FORK)
    vocab = InstalledVocabulary.load(ext, ROOT, FORK)
    meta = json.loads(ext.schema_metadata())
    sec_by_id = {i: name for i, name in enumerate(meta["sections"])}

    # 1. map_summary lookahead fields survive combat encoding and remain visible in combat
    base_combat_frame = ext.encode_public_frame(vocab._raw, json.dumps(combat_state))
    base_combat_vis = _visible_section_counts(base_combat_frame, sec_by_id)
    base_folds = base_combat_frame.scene(0).actor.fold_count

    enriched_combat = copy.deepcopy(combat_state)
    enriched_combat["map"]["entities"].append(
        {
            "ref": "map_summary",
            "entity_type": "map_summary",
            "floors_to_boss": 12,
            "min_elites": 1,
            "max_elites": 3,
            "min_rests": 2,
            "max_rests": 4,
            "min_shops": 1,
            "max_shops": 2,
            "min_events": 1,
            "max_events": 4,
            "min_treasures": 1,
            "max_treasures": 1,
            "next_has_rest": True,
            "next_has_elite": False,
            "next_has_shop": False,
            "next_has_event": True,
            "floors_to_next_rest": 1,
            "floors_to_next_elite": 3,
        }
    )
    # 2. V8: 3-turn previous_intent binds directly to enemy:0 as explicit owner-bound tokens (collision-free without GNN)
    for turns_ago, dmg in [(0, 9), (1, 6), (2, 12)]:
        enriched_combat["entities"].append(
            {
                "entity_type": "previous_intent",
                "owner_ref": "enemy:0",
                "known": True,
                "applicable": True,
                "position": turns_ago,
                "intent": "Attack",
                "damage": dmg,
                "hits": 1,
                "total_damage": dmg,
            }
        )
    enriched_combat_frame = ext.encode_public_frame(vocab._raw, json.dumps(enriched_combat))
    enriched_vis = _visible_section_counts(enriched_combat_frame, sec_by_id)
    assert enriched_vis == {
        **base_combat_vis,
        "map_summary": 1,
        "memory": base_combat_vis.get("memory", 0) + 3,
    }
    assert enriched_combat_frame.scene(0).actor.fold_count == base_folds

    # 3. seen_elite_this_act folds into single run_memory row on non-combat frame
    enriched_map = copy.deepcopy(map_state)
    enriched_map["entities"].append(
        {
            "entity_type": "history_rule",
            "content_id": "seen_elite_this_act",
            "encounter": "ENCOUNTER.KNIGHTS_ELITE",
            "last": True,
        }
    )
    map_frame = ext.encode_public_frame(vocab._raw, json.dumps(enriched_map))
    map_vis = _visible_section_counts(map_frame, sec_by_id)
    assert map_vis["run_memory"] == 1


@pytest.mark.skipif(not _HAS_BRIDGE, reason="Requires local dotnet + tools/sts2-bridge/lib/sts2.dll")
def test_sts2_bridge_static_catalog_matches_v0115() -> None:
    proc = subprocess.run(
        ["dotnet", str(BRIDGE_DLL), "--static-catalog"],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    catalog = json.loads(proc.stdout)
    assert catalog["type"] == "static_catalog"
    assert catalog["model_count"] >= 1800
    expected_playable = {
        "CHARACTER.IRONCLAD",
        "CHARACTER.SILENT",
        "CHARACTER.DEFECT",
        "CHARACTER.REGENT",
        "CHARACTER.NECROBINDER",
        "CHARACTER.FOOL",
    }
    assert expected_playable.issubset(set(catalog["characters"]))
    assert "CHARACTER.DEPRIVED" not in catalog["characters"]
    assert catalog["cards"]["CARD.FEAR"]["card_type"] == "Skill"
    assert catalog["cards"]["CARD.STEADY_CADENCE"]["card_type"] == "Skill"
    assert catalog["cards"]["CARD.STEADY_CADENCE"]["energy_cost"] == 0
    assert catalog["cards"]["CARD.BLOSSOM_SHOT"]["stats"]["Damage"] == 14


@pytest.mark.skipif(not _HAS_BRIDGE, reason="Requires local dotnet + tools/sts2-bridge/lib/sts2.dll")
@pytest.mark.parametrize("character", ["Ironclad", "Fool"])
def test_sts2_bridge_headless_start_run_parity(character: str) -> None:
    payload = json.dumps({"cmd": "start_run", "character": character, "ascension": 0, "seed": "PARITY-1"}) + "\n"
    payload += json.dumps({"cmd": "quit"}) + "\n"
    proc = subprocess.run(
        ["dotnet", str(BRIDGE_DLL)],
        input=payload,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    lines = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    assert len(lines) == 1
    state = lines[0]
    assert state["type"] == "decision"
    assert state["phase"] == "map"
    assert state["paused"] is False
    assert state["progress"]["character"] == f"CHARACTER.{character.upper()}"
    assert state["progress"]["act"] == 1
    assert state["progress"]["hp"] == state["progress"]["max_hp"] > 0
    assert state["progress"]["gold"] == 99
    assert len(state["deck"]) == 10
    assert all(card["zone"] == "deck" for card in state["deck"])

    player_ents = [e for e in state["entities"] if e["entity_type"] == "player"]
    assert len(player_ents) == 1
    assert player_ents[0]["character"] == character.upper()
    assert player_ents[0]["act"] == 1
    assert player_ents[0]["ascension"] == 0

    map_obj = state.get("map") or {}
    map_nodes = [e for e in map_obj.get("entities", []) if e.get("entity_type") == "map_node"]
    map_summaries = [e for e in map_obj.get("entities", []) if e.get("entity_type") == "map_summary"]
    assert len(map_nodes) > 0
    assert len(map_summaries) == 1
    assert "next_has_rest" in map_summaries[0]
    assert "floors_to_boss" in map_summaries[0]
    assert all("floor" in node and "row" not in node and "content_id" in node for node in map_nodes)
    rel_kinds = {r[2] for r in map_obj.get("relations", [])}
    assert "map_child" in rel_kinds

    move_cands = [c for c in state["candidates"] if c["kind"] == "MOVE_TO_NODE"]
    assert len(move_cands) > 0
    assert all(len(c["coord"]) == 2 and c["source_ref"].startswith("map:") for c in move_cands)


@pytest.mark.skipif(not _HAS_BRIDGE, reason="Requires local dotnet + tools/sts2-bridge/lib/sts2.dll")
def test_sts2_bridge_headless_move_to_node_and_encode_public_frame() -> None:
    payload = json.dumps({"cmd": "start_run", "character": "Ironclad", "ascension": 0, "seed": "PARITY-1"}) + "\n"
    payload += json.dumps({"cmd": "action", "index": 0}) + "\n"
    payload += json.dumps({"cmd": "quit"}) + "\n"
    proc = subprocess.run(
        ["dotnet", str(BRIDGE_DLL)],
        input=payload,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    lines = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    assert len(lines) == 2
    initial_state, next_state = lines
    assert initial_state["type"] == "decision"
    assert next_state["type"] == "decision"

    ext = load_native_extension(FORK)
    vocab = InstalledVocabulary.load(ext, ROOT, FORK)
    meta = json.loads(ext.schema_metadata())
    sec_by_id = {i: name for i, name in enumerate(meta["sections"])}

    f0 = ext.encode_public_frame(vocab._raw, json.dumps(initial_state))
    assert f0.in_combat == 0
    f1 = ext.encode_public_frame(vocab._raw, json.dumps(next_state))
    if next_state["in_combat"]:
        kinds = {c["kind"] for c in next_state["candidates"]}
        assert "END_TURN" in kinds
        assert all(c["kind"] in {"PLAY_CARD", "END_TURN", "USE_POTION", "DISCARD_POTION"} for c in next_state["candidates"])
        assert f1.in_combat == 1
        visible = _visible_section_counts(f1, sec_by_id)
        assert "combat" in visible
        assert "deck" not in visible
        assert "map_nodes" not in visible
        sections = {sec_by_id[s]: n for s, n in f1.sections_raw()}
        assert visible["draw_pile"] == sections["draw_pile"] > 0


@pytest.mark.skipif(not _HAS_BRIDGE_TESTS, reason="Requires local dotnet + built Sts2Bridge.Tests.dll")
def test_sts2_bridge_csharp_unit_and_livemod_e2e_against_play_server() -> None:
    # 1. Run C# unit suite (phase classification, event lifecycle, pause/step/refund, run/frame rejection)
    unit_proc = subprocess.run(
        ["dotnet", str(TESTS_DLL)],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    assert "PASS: PhaseClassification" in unit_proc.stdout
    assert "PASS: LifecycleAndGameThreadEvents" in unit_proc.stdout
    assert "PASS: PauseSingleStepAndFailureRefund" in unit_proc.stdout
    assert "PASS: RunSwitchAndFrameChangeRejection" in unit_proc.stdout

    # 2. Run C# LiveModController + BridgeHttpClient directly against the real Python `autospire play` server!
    bundle = json.loads(FROZEN_FIXTURE.read_text(encoding="utf-8"))
    combat_state = bundle["combat_decision"]
    ext = load_native_extension(FORK)
    vocab = InstalledVocabulary.load(ext, ROOT, FORK)
    controller = LivePlayController(
        ext,
        vocab,
        lambda _frame, n, _char: ([2.0] + [0.0] * (n - 1), None),
        greedy=True,
        step_delay_ms=0,
        paused=True,
    )
    server = make_play_server(controller, "127.0.0.1", 0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".json", encoding="utf-8", delete=False) as tf:
            json.dump(combat_state, tf)
            fixture_path = Path(tf.name)
        try:
            e2e_proc = subprocess.run(
                [
                    "dotnet",
                    str(TESTS_DLL),
                    "--play-url",
                    f"http://127.0.0.1:{port}",
                    "--state-fixture",
                    str(fixture_path),
                ],
                capture_output=True,
                text=True,
                check=True,
                timeout=30,
            )
            assert "PASS: LiveMod <-> Python play server E2E" in e2e_proc.stdout
        finally:
            fixture_path.unlink(missing_ok=True)
    finally:
        server.shutdown()
        server.server_close()
