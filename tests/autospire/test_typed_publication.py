from dataclasses import replace
from gc import collect
from hashlib import sha256
from struct import pack
from weakref import ref

import pytest
from protobuf import Oneof

import autospire.observation as observations
from autospire import public_decision_pb as wire
from autospire.actions import BoundActions, CompleteAction
from autospire.combat_action_pb import CombatActionIr, CombatPicker
from autospire.engine.card_parameters import public_parameter
from autospire.engine.transport import _read_struct, _write_struct
from autospire.json_types import JSONObject, JSONValue
from autospire.mlx_model import transitions
from autospire.mlx_model.inputs import SceneRecords
from autospire.observation import project_observation, project_sections
from autospire.publication import (
    AdvanceReceipt,
    AdvanceStop,
    ArchiveContinuity,
    ExecutionEvidence,
    Publication,
)
from autospire.typed_publication import (
    PublicAssets,
    TypedAdvance,
    TypedDecision,
    TypedPublicationError,
    _layout_digest,
    decode_public_reply,
)


def _reward(revision: str) -> wire.PublicDecision:
    return wire.PublicDecision(
        decision="reward_screen", context=wire.PublicContext(), player=wire.PublicPlayer(empty_fields=[7]),
        autospire=wire.PublicScene(
            schema=Publication.schema, action_ir_schema=Publication.action_ir_schema, revision=revision,
            character="CHARACTER.IRONCLAD", card_parameter_format="columns_v1",
            legal_actions=[wire.LegalMove(
                command=wire.PublicCommand(action="leave_rewards", args=wire.MoveArguments()), empty_fields=[2],
            )],
        ),
    )


def _install_scene_asset(reply: wire.PublicReply, kind: int, data: bytes) -> bytes:
    identity = sha256(bytes((kind,)) + data).digest()
    if not any(row.columns_id == identity for row in reply.scene_entity_columns):
        reply.scene_entity_columns.append(wire.InstalledSceneEntityColumns(columns_id=identity, family=kind, data=data))
    return identity


def _number_references(directory: wire.SceneEntityColumns) -> dict[str, bytes]:
    return {name: getattr(directory, name) for name in ("player_numbers", "combat_numbers", "scene_numbers")}


def _entity_fixture(reply: wire.PublicReply, decision: wire.PublicDecision) -> None:
    scene = decision.autospire
    assert scene is not None
    if scene.entity_columns is None:
        scene.entity_columns = wire.SceneEntityColumns()
    directory = scene.entity_columns
    for number, section in enumerate(("effects", "potions", "pets", "relics", "orbs"), 1):
        if not directory.has_field(section) and number not in directory.null_fields:
            directory.null_fields.append(number)
    family = wire.InstalledSceneEntityColumns.Family
    for section, kind, values in (
        ("player_numbers", family.PLAYER_NUMBERS, wire.PlayerNumberColumns(values=pack("<5i", 0, 50, 0, 0, 0), known=3, nulls=8)),
        ("combat_numbers", family.COMBAT_NUMBERS, wire.CombatNumberColumns(values=bytes(32))),
        ("scene_numbers", family.SCENE_NUMBERS, wire.SceneNumberColumns(values=pack("<4i", 1, 0, 0, 0), known=5)),
    ):
        data = values.to_binary()
        if not directory.has_field(section) or getattr(directory, section) == sha256(bytes((kind,)) + data).digest():
            setattr(directory, section, _install_scene_asset(reply, kind, data))
    for section, phases, kind, empty in (
        ("rewards", {"reward_screen", "treasure"}, family.REWARD, wire.RewardColumns),
        ("choices", {"shop", "event_choice", "rest_site", "reward_screen"}, family.CHOICE, wire.ChoiceColumns),
    ):
        if decision.decision in phases and not directory.has_field(section):
            data = empty(presence=wire.SceneColumnPresence()).to_binary()
            setattr(directory, section, _install_scene_asset(reply, kind, data))


def _card_fixture(reply: wire.PublicReply, decision: wire.PublicDecision, rows: tuple[wire.PublicCard, ...]) -> None:
    scene = decision.autospire
    assert scene is not None
    _entity_fixture(reply, decision)

    def columns(selected: list[wire.PublicCard]) -> bytes:
        ids: list[bytes] = []
        offsets = []
        for item in selected:
            definition = wire.CardDefinition(kind=item.kind) if item.has_field("kind") else wire.CardDefinition()
            identity = sha256(b"autospire.card_definition.v1\0" + definition.to_binary()).digest()
            if identity not in ids:
                ids.append(identity)
                if not any(row.definition_id == identity for row in reply.card_definitions):
                    reply.card_definitions.append(wire.InstalledCardDefinition(definition_id=identity, definition=definition))
            offsets.append(ids.index(identity))
        size = len(selected)
        facts = wire.CardColumns(
            refs=[row.ref for row in selected], zones=[row.zone for row in selected], definition_ids=ids, definition_rows=offsets,
            indices=b"".join(pack("<i", row.index) for row in selected),
            costs=bytes(4 * size), star_costs=bytes(4 * size), replay_counts=bytes(4 * size),
            upgrades=b"".join(pack("<i", row.upgrade) for row in selected),
            known=b"".join(pack("<H", row.has_field("index") + 2 * row.has_field("upgrade")
                                + 128 * row.has_field("retain_this_turn")) for row in selected),
            nulls=bytes(2 * size), flags=bytes(4 * row.retain_this_turn for row in selected),
            details=[wire.CardDetail(parameter_columns_v1=row.parameter_columns_v1 or wire.CardParameters(),
                                     after_upgrade=row.after_upgrade) for row in selected],
        )
        identity = sha256(b"autospire.card_columns.v1\0" + facts.to_binary()).digest()
        if not any(row.columns_id == identity for row in reply.card_columns):
            reply.card_columns.append(wire.InstalledCardColumns(columns_id=identity, data=facts.to_binary()))
        return identity

    scene.card_columns = wire.CardSceneColumns(
        deck_id=columns([row for row in rows if row.zone == "deck"]),
        current_id=columns([row for row in rows if row.zone != "deck"]),
    )


def _decode(
    decision: wire.PublicDecision, maps: PublicAssets | None = None, enemies: wire.EnemyColumns | None = None,
    layout: wire.MapLayout | None = None, cards: tuple[wire.PublicCard, ...] = (), *, install_cards: bool = True,
) -> TypedDecision:
    message = wire.PublicReply(body=Oneof(field="decision", value=decision), public_column_epoch=1)
    _card_fixture(message, decision, cards)
    if not install_cards:
        message.card_columns.clear()
        message.card_definitions.clear()
        message.scene_entity_columns.clear()
    if enemies is not None:
        assert decision.autospire is not None
        identity = sha256(b"autospire.enemy_columns.v1\0" + enemies.to_binary()).digest()
        decision.autospire.enemy_columns_id = identity
        message.enemy_columns.append(wire.InstalledEnemyColumns(columns_id=identity, columns=enemies))
    if layout is not None:
        message.layouts.append(wire.InstalledMap(layout_id=_layout_digest(layout), layout=layout))
    body = decode_public_reply(message.to_binary(), _read_struct, maps if maps is not None else PublicAssets())
    assert isinstance(body, TypedDecision)
    return body


def test_typed_scene_projects_values_and_routes_without_diagnostic_conversion(monkeypatch: pytest.MonkeyPatch) -> None:
    typed = _decode(_reward("1"))
    frame = typed.diagnostic()
    cold = project_observation(frame, model_view=True)
    expected = SceneRecords.from_observation(cold)

    def forbidden(_decision: TypedDecision) -> None:
        pytest.fail("model projection materialized a diagnostic decision")

    monkeypatch.setattr(TypedDecision, "diagnostic", forbidden)
    publication = Publication.from_typed(typed)
    binding = BoundActions.bind(publication)
    projected = project_sections(publication, binding, model_view=True, index_scene=True)
    assert projected.canonical() == cold
    assert projected.scene_records == expected
    assert projected.player["hp"] == {"state": "known", "value": 0}
    assert projected.player["gold"] == {"state": "unknown"}
    assert projected.player["block"] == {"state": "not_provided"}
    assert projected.player["combat"] == {"state": "not_applicable"}
    assert projected.scene["entries"] == {"state": "known", "value": []}
    assert binding.space is not None and binding.space.forced_action is not None
    assert binding.route(binding.space.forced_action, "1") == {"cmd": "action", "action": "leave_rewards", "args": {}}
    assert binding.route(binding.space.forced_action, "2") is None


def test_aggregate_columns_preserve_exact_int32_zero_null_and_unpublished_values() -> None:
    decision = _reward("numbers")
    reply = wire.PublicReply(body=Oneof(field="decision", value=decision), public_column_epoch=1)
    _entity_fixture(reply, decision)
    assert decision.autospire is not None and decision.autospire.entity_columns is not None
    directory = decision.autospire.entity_columns
    family = wire.InstalledSceneEntityColumns.Family
    reply.scene_entity_columns = [item for item in reply.scene_entity_columns
                                 if item.family not in (family.PLAYER_NUMBERS, family.COMBAT_NUMBERS)]
    directory.player_numbers = _install_scene_asset(reply, family.PLAYER_NUMBERS, wire.PlayerNumberColumns(
        values=pack("<5i", 0, 16_777_217, -5, 0, 0), known=0b00111, nulls=0b01000,
    ).to_binary())
    directory.combat_numbers = _install_scene_asset(reply, family.COMBAT_NUMBERS, wire.CombatNumberColumns(
        values=pack("<8i", 3, 0, 4, 0, 5, 2, 0, 0), known=0b00110111, nulls=0b01001000,
    ).to_binary())
    registry = PublicAssets()
    initial = decode_public_reply(reply.to_binary(), _read_struct, registry)
    assert isinstance(initial, TypedDecision)
    assert initial.fields["player"] == {"deck": [], "hp": 0, "max_hp": 16_777_217, "block": -5, "gold": None}
    assert initial.fields["energy"] == 0 and initial.fields["draw_pile_count"] is None
    assert initial.extensions["player_turn"] == 2 and initial.extensions["stars"] is None
    assert "orb_slots" not in initial.extensions
    diagnostic = initial.diagnostic()
    assert diagnostic["player"] == initial.fields["player"]
    assert diagnostic["context"] == {"act": 1, "ascension": 0}
    assert diagnostic["round"] == 3 and diagnostic["autospire"]["stars"] is None
    reply.scene_entity_columns.clear()
    repeated = decode_public_reply(reply.to_binary(), _read_struct, registry)
    assert isinstance(repeated, TypedDecision) and repeated.same_state(initial)
    original_block = next(block for block in initial.retained_public_columns if block.kind == "player_numbers")
    assert next(block for block in repeated.retained_public_columns if block.kind == "player_numbers") is original_block
    assert original_block.nbytes == 20 and original_block.numeric["max_hp"].tolist() == [16_777_217]
    assert not original_block.numeric["max_hp"].flags.writeable

    directory.null_fields.append(11)
    directory.clear_field("player_numbers")
    with pytest.raises(TypedPublicationError, match="Missing scene number columns: player_numbers"):
        decode_public_reply(reply.to_binary(), _read_struct, registry)


@pytest.mark.parametrize(("known", "nulls", "number"), [(1, 1, 0), (32, 0, 0), (0, 0, 2)])
def test_aggregate_columns_reject_invalid_external_presence(known: int, nulls: int, number: int) -> None:
    decision = _reward("bad-numbers")
    reply = wire.PublicReply(body=Oneof(field="decision", value=decision), public_column_epoch=1)
    _entity_fixture(reply, decision)
    family = wire.InstalledSceneEntityColumns.Family.PLAYER_NUMBERS
    reply.scene_entity_columns = [item for item in reply.scene_entity_columns if item.family != family]
    assert decision.autospire is not None and decision.autospire.entity_columns is not None
    decision.autospire.entity_columns.player_numbers = _install_scene_asset(reply, family, wire.PlayerNumberColumns(
        values=pack("<5i", number, 0, 0, 0, 0), known=known, nulls=nulls,
    ).to_binary())
    with pytest.raises(TypedPublicationError, match="Invalid player_numbers"):
        decode_public_reply(reply.to_binary(), _read_struct, PublicAssets())


def test_typed_advance_uses_ordered_revision_owned_successors_and_progress() -> None:
    before = Publication.from_typed(_decode(_reward("before"), enemies=wire.EnemyColumns(
        refs=["before:enemy:0"], kinds=["MONSTER.FOG"], slots=[""], indices=[0], hp_visibility=["hidden"],
        presence=bytes((1,)), hp=bytes(4), max_hp=bytes(4), block=bytes(4), intent_ends=[0], cue_ends=[0],
    )))
    terminal = _reward("after")
    assert terminal.autospire is not None
    terminal.autospire.legal_actions.clear()
    terminal.autospire.empty_fields.append(8)
    terminal.decision, terminal.victory, terminal.outcome_source = "game_over", False, "player_death_completed"
    advance = wire.PublicAdvance(version=2, start_revision="before", stop="terminal", steps=[wire.DecisionStep(
        command=wire.PublicCommand(action="leave_rewards", args=wire.MoveArguments()), after=terminal, completed=True,
        execution_progress=wire.ExecutionProgress(change=Oneof(field="zero", value=wire.EmptyFact())),
        entity_continuity=wire.EntityContinuity(from_revision="before", to_revision="after", removed_enemies=[0]),
    )])
    reply = wire.PublicReply(body=Oneof(field="advance", value=advance), public_column_epoch=1)
    _entity_fixture(reply, terminal)
    payload = reply.to_binary()
    parsed = decode_public_reply(payload, _read_struct, PublicAssets())
    assert isinstance(parsed, TypedAdvance)
    submitted = {"cmd": "advance", "revision": "before", "max_steps": 2}
    receipt = AdvanceReceipt.parse(before, parsed, submitted)
    assert receipt.stop is AdvanceStop.TERMINAL
    assert receipt.final.revision == "after" and receipt.final.frame["victory"] is False
    assert receipt.transitions[0].evidence.progress.value == {
        "state": "known", "value": {"floors_by_act": [0, 0, 0], "bosses_by_act": [0, 0, 0]},
    }
    proof = ArchiveContinuity(removed_enemies=(0,))
    assert receipt.transitions[0].evidence.continuity == proof
    diagnostic = AdvanceReceipt.parse(Publication(before.diagnostic()), parsed.diagnostic(), submitted)
    assert diagnostic.final.is_terminal and diagnostic.transitions[0].evidence.continuity == proof
    assert receipt.transitions[0].before is before
    with pytest.raises(ValueError, match="Invalid CLI advance receipt"):
        AdvanceReceipt.parse(before, replace(parsed, start_revision="wrong"), submitted)
    with pytest.raises(ValueError, match="Unfinished command carries entity continuity"):
        AdvanceReceipt.parse(before, replace(parsed, steps=(replace(parsed.steps[0], completed=False),)), submitted)


def test_typed_direct_receipt_decodes_zero_row_and_checks_native_revisions() -> None:
    before = Publication.from_typed(_decode(_reward("before")))
    decision = _reward("after")
    decision.entity_continuity = wire.EntityContinuity(
        from_revision="before", to_revision="after", hand=[wire.EntityContinuation(before=0, after=0)],
    )
    after = Publication.from_typed(_decode(decision))
    command: JSONObject = {"cmd": "action", "action": "leave_rewards", "args": {}}
    proof = ArchiveContinuity(hand_pairs=((0, 0),))
    assert before.has_same_public_state(after)
    assert ExecutionEvidence.from_receipt(before, command, after).continuity == proof
    assert after.frame["entity_continuity"] == proof.to_receipt("before", "after")
    with pytest.raises(ValueError, match="bind the native revisions"):
        ExecutionEvidence.from_receipt(Publication.from_typed(_decode(_reward("stale"))), command, after)


@pytest.mark.parametrize(("pairs", "error"), [
    ([wire.EntityContinuation(before=0)], "Invalid entity continuity row pair"),
    ([wire.EntityContinuation(before=0, after=0), wire.EntityContinuation(before=0, after=1)], "Duplicate"),
    ([wire.EntityContinuation(before=0, after=0), wire.EntityContinuation(before=1, after=0)], "Duplicate"),
])
def test_typed_direct_receipt_rejects_ambiguous_rows(pairs: list[wire.EntityContinuation], error: str) -> None:
    before = Publication.from_typed(_decode(_reward("before")))
    decision = _reward("after")
    decision.entity_continuity = wire.EntityContinuity(from_revision="before", to_revision="after", play=pairs)
    after = Publication.from_typed(_decode(decision))
    with pytest.raises(ValueError, match=error):
        ExecutionEvidence.from_receipt(before, {"cmd": "action", "action": "leave_rewards", "args": {}}, after)


def test_typed_map_reuses_verified_static_layout_and_preserves_visit_order() -> None:
    layout = wire.MapLayout(refs=["n0", "n1"], kinds=["Ancient", "Monster"], rows=[0, 1], cols=[0, 1],
                            child_ends=[1, 1], children=[1], encounter_ids=["", ""], ancient_icon_ids=["", ""])
    first, last = _reward("first"), _reward("last")
    assert first.autospire is not None and last.autospire is not None
    identity = _layout_digest(layout)
    first.autospire.map = wire.PublicMap(layout_id=identity, visited=[0], current=0)
    last.autospire.map = wire.PublicMap(layout_id=identity, visited=[1, 0], current=1)
    same_map = wire.PublicDecision.from_binary(first.to_binary())
    maps = PublicAssets()
    start = _decode(first, maps, layout=layout)
    other_session = _decode(same_map, layout=layout)
    end = _decode(last, maps, install_cards=False)
    assert start.same_state(other_session) and not start.same_state(end)
    a = project_observation(Publication.from_typed(start), model_view=True)["scene"]
    b = project_observation(Publication.from_typed(end), model_view=True)["scene"]
    assert isinstance(a, dict) and isinstance(b, dict)
    a_map = a["map"]["value"]
    b_map = b["map"]["value"]
    assert a_map["layout"] is b_map["layout"]
    assert b_map["visited"]["value"] == [{"row": 0, "col": 0}, {"row": 1, "col": 1}]
    with pytest.raises(TypedPublicationError, match="Unresolved public map layout"):
        _decode(last)
    first.autospire.map.layout_id = b"0" * 32
    with pytest.raises(TypedPublicationError, match="Unresolved public map layout"):
        _decode(first, layout=layout)


def test_typed_empty_map_is_unpublished_outside_map_selection() -> None:
    raw = _reward("empty-map")
    assert raw.autospire is not None
    layout = wire.MapLayout()
    identity = _layout_digest(layout)
    raw.autospire.map = wire.PublicMap(layout_id=identity)
    maps = PublicAssets()
    reply = wire.PublicReply(body=Oneof(field="decision", value=raw), public_column_epoch=1, layouts=[
        wire.InstalledMap(layout_id=identity, layout=layout),
    ])
    _card_fixture(reply, raw, ())
    decoded = decode_public_reply(reply.to_binary(), _read_struct, maps)
    assert isinstance(decoded, TypedDecision)
    diagnostic = decoded.diagnostic()
    assert diagnostic["autospire"]["map"] == []
    for decision in (decoded, _decode(raw, maps, install_cards=False)):
        projected = project_observation(Publication.from_typed(decision), model_view=True)
        assert projected == project_observation(diagnostic, model_view=True)
        assert projected["scene"]["map"] == {"state": "not_provided"}

    raw.decision = "map_select"
    raw.autospire.entity_columns = None
    publication = Publication.from_typed(_decode(raw, maps, install_cards=False))
    binding = BoundActions(publication.revision, None, {"type": "map"})
    with pytest.raises(ValueError, match="map decision has no known map"):
        project_observation(publication, binding, model_view=True)


@pytest.mark.parametrize("field", ["visited", "current", "quest_markers"])
def test_typed_empty_map_rejects_node_indices(field: str) -> None:
    raw = _reward("empty-map")
    assert raw.autospire is not None
    layout = wire.MapLayout()
    state = wire.PublicMap(layout_id=_layout_digest(layout))
    setattr(state, field, 0 if field == "current" else [0])
    raw.autospire.map = state
    with pytest.raises(TypedPublicationError, match="Invalid .*map node ind(ex|ices)"):
        _decode(raw, layout=layout)


def test_typed_reply_rejects_conflicting_presence_and_struct_decisions() -> None:
    decision = _reward("1")
    assert decision.autospire is not None
    decision.autospire.null_fields.append(3)
    with pytest.raises(TypedPublicationError, match="Conflicting or unknown null"):
        _decode(decision)
    payload = wire.PublicReply(body=Oneof(field="control", value=_write_struct({"type": "decision"}))).to_binary()
    with pytest.raises(TypedPublicationError, match="typed reply branch"):
        decode_public_reply(payload, _read_struct, PublicAssets())


def test_crystal_column_epoch_drops_references_and_preserves_borrowed_buffers() -> None:
    def identity(domain: bytes, data: bytes) -> bytes:
        return sha256(domain + b"\0" + data).digest()

    layout = wire.CrystalLayout(refs=[f"cell-{index}" for index in range(121)])
    layout_id = identity(b"autospire.crystal_layout.v1", layout.to_binary())
    values = wire.CrystalCells(hidden=b"\0\0\1" + bytes(118), item_kind=b"\1\2" + bytes(119),
                              rarity=[""] * 121, big_gold=b"\0\1" + bytes(119))
    cells_id = identity(b"autospire.crystal_cells.v1", values.to_binary())
    decision = _reward("crystal")
    decision.decision = "event_choice"
    decision.minigame = "crystal_sphere"
    decision.crystal_context = wire.CrystalContext(
        grid_width=11, grid_height=11, divinations_remaining=0, cell_visibility_source="native_mask_border_clipped",
    )
    decision.crystal_board = wire.CrystalBoard(layout_id=layout_id, cells_id=cells_id)
    reply = wire.PublicReply(body=Oneof(field="decision", value=decision), public_column_epoch=3,
                             crystal_layouts=[wire.InstalledCrystalLayout(layout_id=layout_id, layout=layout)],
                             crystal_cells=[wire.InstalledCrystalCells(cells_id=cells_id, cells=values)])
    _entity_fixture(reply, decision)
    assets = PublicAssets()
    snapshot = decode_public_reply(reply.to_binary(), _read_struct, assets)
    assert isinstance(snapshot, TypedDecision) and snapshot.crystal is not None
    columns = snapshot.crystal
    assert columns.matches_hidden("cell-2", 2, 0)
    cells = columns.project()["cells"]
    assert isinstance(cells, list)
    assert cells[:4] == [
        {"x": 0, "y": 0, "visibility": "revealed", "item": {"state": "known", "value": {"kind": "empty"}}},
        {"x": 1, "y": 0, "visibility": "revealed", "item": {"state": "known", "value": {
            "kind": "gold", "big_gold": {"state": "known", "value": False},
        }}},
        {"x": 2, "y": 0, "visibility": "hidden"},
        {"x": 3, "y": 0, "visibility": "revealed", "item": {"state": "unknown"}},
    ]
    references = wire.PublicReply(body=reply.body, public_column_epoch=3)
    repeated = decode_public_reply(references.to_binary(), _read_struct, assets)
    assert isinstance(repeated, TypedDecision) and repeated.crystal is not None
    assert repeated.crystal._cells is columns._cells
    assert repeated.retained_public_columns == snapshot.retained_public_columns
    state_block = next(block for block in repeated.retained_public_columns if block.kind == "crystal_cells")
    assert state_block.nbytes == 3 * 121
    assert state_block.numeric["hidden"].dtype.str == "|u1"
    assert not state_block.numeric["hidden"].flags.writeable
    references.public_column_epoch = 0
    with pytest.raises(TypedPublicationError, match="epoch"):
        decode_public_reply(references.to_binary(), _read_struct, assets)

    next_run = _reward("next-run")
    cleared = wire.PublicReply(body=Oneof(field="decision", value=next_run), public_column_epoch=4)
    _entity_fixture(cleared, next_run)
    decode_public_reply(cleared.to_binary(), _read_struct, assets)
    references.public_column_epoch = 3
    with pytest.raises(TypedPublicationError, match="epoch"):
        decode_public_reply(references.to_binary(), _read_struct, assets)
    references.public_column_epoch = 4
    with pytest.raises(TypedPublicationError, match="Unknown crystal board reference"):
        decode_public_reply(references.to_binary(), _read_struct, assets)
    assert columns.project()["cells"] == cells

    # A changed content block with the previous digest fails before binding.
    reply.public_column_epoch = 5
    values.hidden = bytes(121)
    with pytest.raises(TypedPublicationError, match="asset identity"):
        decode_public_reply(reply.to_binary(), _read_struct, assets)


def test_enemy_columns_preserve_exact_values_order_and_declared_child_bounds() -> None:
    enemies = wire.EnemyColumns(
        refs=["second", "first"], kinds=["MONSTER.JAW_WORM", "MONSTER.FOG"], slots=["", ""],
        indices=[4, 2], hp_visibility=["numbers", "hidden"], presence=bytes((0b111111, 0b000001)),
        hp=pack("<2i", 0, 0), max_hp=pack("<2i", 16_777_217, 0), block=pack("<2i", 0, 5),
        intent_ends=[1, 1], intents=[wire.Intent(type="Attack", damage=0)], cue_ends=[0, 0],
    )
    decision = _reward("enemies")
    decision.enemies = [wire.EnemyFace(name="Jaw Worm", intends_attack=True), wire.EnemyFace(name="Fog")]
    snapshot = _decode(decision, enemies=enemies)
    canonical = snapshot.diagnostic()
    rows = canonical["autospire"]["enemies"]
    assert [row["index"] for row in rows] == [4, 2]
    assert rows[0] == {"ref": "second", "kind": "MONSTER.JAW_WORM", "index": 4, "slot": "",
                       "hp_visibility": "numbers", "hp": 0, "max_hp": 16_777_217, "block": 0,
                       "intents": [{"type": "Attack", "damage": 0}], "lethal_cues": []}
    assert rows[1] == {"ref": "first", "kind": "MONSTER.FOG", "index": 2, "slot": None,
                       "hp_visibility": "hidden", "hp": None, "max_hp": None, "block": 5, "intents": None}
    assert canonical["enemies"][0]["max_hp"] == 16_777_217
    assert [face["index"] for face in canonical["enemies"]] == [4, 2]
    assert [face["name"] for face in snapshot.fields["enemies"]] == ["Jaw Worm", "Fog"]
    block = snapshot.retained_public_columns[0]
    assert block.numeric["max_hp"].tolist() == [16_777_217, 0]
    assert block.numeric["max_hp"].dtype.str == "<i4" and not block.numeric["max_hp"].flags.writeable
    assert block.nbytes == 2 * (3 * 4 + 1)
    bad = _reward("duplicate-enemy-display")
    # Reserved field 1 was the display index.
    bad.enemies = [wire.EnemyFace.from_binary(b"\x08\x08"), wire.EnemyFace(name="Fog")]
    with pytest.raises(TypedPublicationError, match="Enemy display duplicates an exact enemy field"):
        _decode(bad, enemies=enemies)
    enemies.intent_ends[0] = 2
    with pytest.raises(TypedPublicationError, match="child range"):
        _decode(decision, enemies=enemies)


def test_inventory_faces_restore_potion_slots_and_orb_positions_from_exact_rows() -> None:
    raw = _reward("inventory-display")
    assert raw.player is not None and raw.autospire is not None
    raw.player.potions = [wire.InventoryFace(name="Potion A", description="First text"), wire.InventoryFace(name="Potion B")]
    raw.orbs = [wire.OrbFace(name="Orb A"), wire.OrbFace(name="Orb B")]
    potion = wire.PotionColumns(
        ref=["potion-a", "potion-b"], kind=["POTION.A", "POTION.B"], index=pack("<2i", 0, 2), slot=pack("<2i", 1, 3),
        target_type=["", ""], usage=["", ""], presence=wire.SceneColumnPresence(known=b"\x0f\x0f", nulls=bytes(2), empty=bytes(2)),
    )
    orb = wire.OrbColumns(
        ref=["orb-a", "orb-b"], kind=["ORB.A", "ORB.B"], position=pack("<2i", 0, 1), passive=bytes(8), evoke=bytes(8),
        activation_glow=bytes(2), numeric_labels=["", ""],
        presence=wire.SceneColumnPresence(known=b"\x07\x07", nulls=b"\0\x08", empty=bytes(2)),
    )
    reply = wire.PublicReply(body=Oneof(field="decision", value=raw), public_column_epoch=1)
    family = wire.InstalledSceneEntityColumns.Family
    raw.autospire.entity_columns = wire.SceneEntityColumns(
        potions=_install_scene_asset(reply, family.POTION, potion.to_binary()),
        orbs=_install_scene_asset(reply, family.ORB, orb.to_binary()),
    )
    _card_fixture(reply, raw, ())
    snapshot = decode_public_reply(reply.to_binary(), _read_struct, PublicAssets())
    assert isinstance(snapshot, TypedDecision)
    expected = [
        {"name": "Potion A", "description": "First text", "index": 0, "slot": 1},
        {"name": "Potion B", "index": 2, "slot": 3},
    ]
    assert snapshot.fields["player"]["potions"] == snapshot.diagnostic()["player"]["potions"] == expected
    assert snapshot.fields["orbs"] == snapshot.diagnostic()["orbs"] == [{"name": "Orb A", "index": 0}, {"name": "Orb B", "index": 1}]
    assert snapshot.extensions["orbs"][1]["passive"] is None and "passive" not in snapshot.extensions["orbs"][0]
    original = raw.player.potions[0]
    for spoofed in (wire.InventoryFace.from_binary(b"\x18\x02"), wire.InventoryFace(null_fields=[4])):
        raw.player.potions[0] = spoofed
        with pytest.raises(TypedPublicationError, match="Potion display duplicates an exact slot or index"):
            decode_public_reply(reply.to_binary(), _read_struct, PublicAssets())
    raw.player.potions[0] = original
    original_orb = raw.orbs[0]
    for spoofed_orb in (wire.OrbFace.from_binary(b"\x08\x00"), wire.OrbFace(null_fields=[1])):
        raw.orbs[0] = spoofed_orb
        with pytest.raises(TypedPublicationError, match="Orb display duplicates an exact index"):
            decode_public_reply(reply.to_binary(), _read_struct, PublicAssets())
    raw.orbs[0] = original_orb
    raw.player.potions.pop()
    with pytest.raises(TypedPublicationError, match="Potion display does not match the exact holder rows"):
        decode_public_reply(reply.to_binary(), _read_struct, PublicAssets())


def test_combat_faces_restore_hand_identities_and_nullable_power_amounts() -> None:
    raw = _reward("combat-display")
    raw.decision = "combat_play"
    assert raw.autospire is not None
    raw.hand = [wire.CardFace(name="Strike", description="Hand text"), wire.CardFace(name="Defend")]
    raw.player_powers = [wire.PowerFace(name="Zero"), wire.PowerFace(name="No counter"), wire.PowerFace(name="Negative")]
    power = wire.PowerColumns(
        ref=["power-a", "power-b", "power-c"], kind=["POWER.A", "POWER.B", "POWER.C"], owner=["player"] * 3,
        amount=pack("<3i", 0, 0, -2), stack_type=[""] * 3, power_type=[""] * 3,
        presence=wire.SceneColumnPresence(known=b"\x0f\x07\x0f", nulls=b"\0\x08\0", empty=bytes(3)),
    )
    reply = wire.PublicReply(body=Oneof(field="decision", value=raw), public_column_epoch=1)
    raw.autospire.entity_columns = wire.SceneEntityColumns(
        effects=_install_scene_asset(reply, wire.InstalledSceneEntityColumns.Family.POWER, power.to_binary()),
    )
    _card_fixture(reply, raw, (
        wire.PublicCard(ref="first", kind="CARD.STRIKE", zone="hand", index=0),
        wire.PublicCard(ref="second", kind="CARD.DEFEND", zone="hand", index=4),
    ))
    snapshot = decode_public_reply(reply.to_binary(), _read_struct, PublicAssets())
    assert isinstance(snapshot, TypedDecision)
    rendered = snapshot.diagnostic()
    assert snapshot.fields["hand"] == rendered["hand"] == [
        {"name": "Strike", "description": "Hand text", "index": 0, "id": "CARD.STRIKE"},
        {"name": "Defend", "index": 4, "id": "CARD.DEFEND"},
    ]
    assert snapshot.fields["player_powers"] == rendered["player_powers"] == [
        {"name": "Zero", "amount": 0}, {"name": "No counter", "amount": None}, {"name": "Negative", "amount": -2},
    ]
    original = raw.player_powers[0]
    for spoofed_power in (wire.PowerFace.from_binary(b"\x18\x02"), wire.PowerFace(null_fields=[3])):
        raw.player_powers[0] = spoofed_power
        with pytest.raises(TypedPublicationError, match="Power display duplicates an exact counter"):
            decode_public_reply(reply.to_binary(), _read_struct, PublicAssets())
    raw.player_powers[0] = original
    for spoofed in (wire.CardFace(id="CARD.WRONG"), wire.CardFace(index=0),
                    wire.CardFace(null_fields=[1]), wire.CardFace(null_fields=[2])):
        raw.hand[0] = spoofed
        with pytest.raises(TypedPublicationError, match="Hand display duplicates an exact card identity or index"):
            decode_public_reply(reply.to_binary(), _read_struct, PublicAssets())


@pytest.mark.parametrize("price", [None, 0, 16_777_217])
def test_shop_display_price_comes_from_the_exact_removal_offer(price: int | None) -> None:
    raw = _reward("removal-price")
    raw.decision = "shop"
    assert raw.autospire is not None
    price_bit = 1 << 12
    known = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 7) | (1 << 10) | (1 << 11) | (1 << 17)
    choice = wire.ChoiceColumns(
        ref=["shop-removal"], kind=["remove_card"], action=["remove_card"], context=[""], event_id=[""],
        page_key=[""], option_key=[""], offer_kind=["service"], definition_id=[""], argument=[""],
        index=bytes(4), enabled=b"\0", price=pack("<i", price or 0), card=[""], used=bytes((price is None,)),
        title=[""], description=[""], lethal_warning=b"\0", tool=[""], cell_ref=[""],
        presence=wire.SceneColumnPresence(known=pack("<I", known | (price_bit if price is not None else 0)),
                                          nulls=pack("<I", price_bit if price is None else 0), empty=bytes(4)),
    )
    reply = wire.PublicReply(body=Oneof(field="decision", value=raw), public_column_epoch=1)
    raw.autospire.entity_columns = wire.SceneEntityColumns(
        choices=_install_scene_asset(reply, wire.InstalledSceneEntityColumns.Family.CHOICE, choice.to_binary()),
    )
    _card_fixture(reply, raw, ())
    snapshot = decode_public_reply(reply.to_binary(), _read_struct, PublicAssets())
    assert isinstance(snapshot, TypedDecision)
    assert snapshot.fields["card_removal_cost"] == snapshot.diagnostic()["card_removal_cost"] == price
    # Reserved field 25 was the top-level shop removal price.
    duplicate = wire.PublicDecision.from_binary(raw.to_binary() + b"\xc8\x01\x02")
    reply.body = Oneof(field="decision", value=duplicate)
    with pytest.raises(TypedPublicationError, match="Shop display duplicates an exact card removal price"):
        decode_public_reply(reply.to_binary(), _read_struct, PublicAssets())
    raw.null_fields.append(25)
    reply.body = Oneof(field="decision", value=raw)
    with pytest.raises(TypedPublicationError, match="Shop display duplicates an exact card removal price"):
        decode_public_reply(reply.to_binary(), _read_struct, PublicAssets())


def test_shop_restores_only_stocked_prices_and_keeps_independent_unstocked_prices() -> None:
    raw = _reward("shelf-price")
    raw.decision = "shop"
    assert raw.autospire is not None
    raw.cards = [wire.CardFace(index=0, is_stocked=True, name="Sale"), wire.CardFace(index=1, is_stocked=False, cost=23)]
    raw.relics = [wire.ShelfFace(index=3, is_stocked=True, name="Relic")]
    raw.potions = [wire.ShelfFace(index=0, is_stocked=False, cost=9), wire.ShelfFace(index=1, is_stocked=True, name="Potion")]
    known = sum(1 << (number - 1) for number in (1, 2, 3, 8, 11, 12, 13))
    choices = wire.ChoiceColumns(
        ref=["slot-card", "slot-relic", "slot-potion"], kind=["CARD.SALE", "RELIC.A", "POTION.B"],
        action=["buy_card", "buy_relic", "buy_potion"], context=[""] * 3, event_id=[""] * 3,
        page_key=[""] * 3, option_key=[""] * 3, offer_kind=["card", "relic", "potion"], definition_id=[""] * 3,
        argument=[""] * 3, index=pack("<3i", 0, 3, 1), enabled=bytes(3), price=pack("<3i", 0, 16_777_217, 11),
        card=[""] * 3, used=bytes(3), title=[""] * 3, description=[""] * 3, lethal_warning=bytes(3),
        tool=[""] * 3, cell_ref=[""] * 3,
        presence=wire.SceneColumnPresence(known=pack("<I", known) * 3, nulls=bytes(12), empty=bytes(12)),
    )
    reply = wire.PublicReply(body=Oneof(field="decision", value=raw), public_column_epoch=1)
    raw.autospire.entity_columns = wire.SceneEntityColumns(
        choices=_install_scene_asset(reply, wire.InstalledSceneEntityColumns.Family.CHOICE, choices.to_binary()),
    )
    _card_fixture(reply, raw, ())
    snapshot = decode_public_reply(reply.to_binary(), _read_struct, PublicAssets())
    assert isinstance(snapshot, TypedDecision)
    rendered = snapshot.diagnostic()
    for shelf, expected in (("cards", [0, 23]), ("relics", [16_777_217]), ("potions", [9, 11])):
        assert snapshot.fields[shelf] == rendered[shelf]
        assert [row["cost"] for row in rendered[shelf]] == expected
    raw.cards[0].cost = 0
    with pytest.raises(TypedPublicationError, match="Stocked shelf display duplicates an exact price"):
        decode_public_reply(reply.to_binary(), _read_struct, PublicAssets())
    for face, number in ((raw.cards[0], 9), (raw.relics[0], 4), (raw.potions[1], 4)):
        face.cost = 777
        with pytest.raises(TypedPublicationError, match="Stocked shelf display duplicates an exact price"):
            decode_public_reply(reply.to_binary(), _read_struct, PublicAssets())
        face.clear_field("cost")
        face.null_fields.append(number)
        with pytest.raises(TypedPublicationError, match="Stocked shelf display duplicates an exact price"):
            decode_public_reply(reply.to_binary(), _read_struct, PublicAssets())
        face.null_fields.clear()
    raw.relics[0].is_stocked = False
    with pytest.raises(TypedPublicationError, match="Stocked shelf display does not match the exact offers"):
        decode_public_reply(reply.to_binary(), _read_struct, PublicAssets())


def test_card_columns_share_the_deck_and_definition_across_a_current_change() -> None:
    def reply(revision: str, upgrade: int) -> wire.PublicReply:
        decision = _reward(revision)
        publication = wire.PublicReply(body=Oneof(field="decision", value=decision), public_column_epoch=1)
        _card_fixture(publication, decision, (
            wire.PublicCard(ref="deck-1", zone="deck", kind="CARD.STRIKE", upgrade=0),
            wire.PublicCard(ref="hand-1", zone="hand", kind="CARD.STRIKE", upgrade=upgrade, retain_this_turn=False),
        ))
        return publication

    assets = PublicAssets()
    first = reply("1", 16_777_217)
    assert len(first.card_definitions) == 1 and len(first.card_columns) == 2
    original = decode_public_reply(first.to_binary(), _read_struct, assets)
    assert isinstance(original, TypedDecision)
    next_reply = reply("2", 16_777_218)
    next_reply.card_definitions.clear()
    next_reply.card_columns = next_reply.card_columns[1:]
    next_reply.scene_entity_columns.clear()
    following = decode_public_reply(next_reply.to_binary(), _read_struct, assets)
    assert isinstance(following, TypedDecision)
    assert original.retained_public_columns[0] is following.retained_public_columns[0]
    assert original.retained_public_columns[1] is not following.retained_public_columns[1]
    assert original.retained_public_columns[1].numeric["upgrade"].tolist() == [16_777_217]
    assert not original.retained_public_columns[1].numeric["upgrade"].flags.writeable
    assert [row["ref"] for row in following.extensions["cards"]] == ["deck-1", "hand-1"]
    assert following.extensions["cards"][1]["upgrade"] == 16_777_218
    assert following.extensions["cards"][1]["retain_this_turn"] is False
    first.card_columns.clear()
    first.card_definitions.clear()
    first.scene_entity_columns.clear()
    with pytest.raises(TypedPublicationError, match="Unknown card scene column reference"):
        decode_public_reply(first.to_binary(), _read_struct, assets)


def test_independent_public_sessions_share_validated_buffer_until_its_last_borrower() -> None:
    from autospire.typed_publication import public_column_residency

    collect()
    original = public_column_residency()
    card = wire.PublicCard(ref="shared-exact-deck", zone="deck", kind="CARD.STRIKE", upgrade=16_777_219)
    left = _decode(_reward("first"), cards=(card,))
    first = public_column_residency()
    assert first == {
        "blocks": original["blocks"] + len(left.retained_public_columns),
        "numeric_bytes": original["numeric_bytes"] + sum(block.nbytes for block in left.retained_public_columns),
    }
    right = _decode(_reward("second"), cards=(card,))
    assert public_column_residency() == first
    shared = left.retained_public_columns[0]
    assert right.retained_public_columns[0] is shared
    assert right.retained_public_columns[0].numeric["upgrade"] is shared.numeric["upgrade"]
    assert shared.numeric["upgrade"].tolist() == [16_777_219]
    weak = ref(shared)
    del shared, left
    assert weak() is right.retained_public_columns[0]
    del right
    collect()
    assert weak() is None
    assert public_column_residency() == original


def test_archived_scene_retains_exact_values_and_numeric_views_without_card_protobuf() -> None:
    assets = PublicAssets()
    decimal = "1.0000000000000000000000000001"
    typed = _decode(_reward("before"), assets, cards=(wire.PublicCard(
        ref="deck-0", zone="deck", kind="CARD.STRIKE", upgrade=16_777_217,
        parameter_columns_v1=wire.CardParameters(
            name=["Amount"], type=["System.Decimal"], field=[0], tags=b"\0",
            target=[wire.OptionalText()], value=[wire.OptionalText(value=decimal)],
        ),
    ),))
    assert typed._cards is not None
    old_detail = ref(typed._cards.deck.details[0])
    publication = Publication.from_typed(typed)
    binding = BoundActions.bind(publication)
    projected = project_sections(publication, binding, model_view=True, index_scene=True)
    assert projected.scene_records is not None
    archived = publication.bind_public_scene(projected.scene_records)
    assert archived.public_columns[0] is typed.retained_public_columns[0]

    _decode(_reward("after"), assets, install_cards=False)
    assert old_detail() is not None  # The old live publication can still diagnose the card.
    assert publication.diagnostic()["autospire"]["cards"][0]["upgrade"] == 16_777_217
    del typed, publication, binding, projected
    collect()

    assert old_detail() is None
    upgrades = archived.public_columns[0].numeric["upgrade"]
    assert isinstance(upgrades.base, bytes) and not upgrades.flags.writeable
    assert upgrades.tolist() == [16_777_217]
    card = next(entity.record.fields for entity in archived.entities if entity.record.kind == "card_group")
    assert card["description"]["parameters"]["instance_base"]["value"][0]["value"] == {
        "state": "known", "value": {"kind": "decimal", "value": decimal},
    }


def test_inventory_columns_preserve_zero_null_empty_and_relationship_identity() -> None:
    family = wire.InstalledSceneEntityColumns.Family
    power = wire.PowerColumns(
        ref=["buff"], kind=["POWER.STRENGTH_POWER"], owner=["player"], amount=pack("<i", 0),
        stack_type=["Counter"], power_type=["Buff"],
        presence=wire.SceneColumnPresence(known=b"\x3f", nulls=b"\0", empty=b"\x40"),
    )
    pets = wire.PetColumns(
        ref=["osty"], kind=["MONSTER.OSTY"], hp=pack("<i", 16_777_217), max_hp=pack("<i", 0),
        hp_visibility=["numbers"], block=pack("<i", -2), alive=b"\0",
        presence=wire.SceneColumnPresence(known=b"\x77", nulls=b"\x08", empty=b"\x80"),
    )
    empty = wire.RelicColumns(presence=wire.SceneColumnPresence())

    def install(kind: wire.InstalledSceneEntityColumns.Family, columns: wire.PowerColumns | wire.PetColumns | wire.RelicColumns,
                ) -> wire.InstalledSceneEntityColumns:
        data = columns.to_binary()
        return wire.InstalledSceneEntityColumns(columns_id=sha256(bytes((kind,)) + data).digest(), family=kind, data=data)

    effect, summon, held = install(family.POWER, power), install(family.PET, pets), install(family.RELIC, empty)
    decision = _reward("inventory")
    assert decision.autospire is not None
    decision.autospire.entity_columns = wire.SceneEntityColumns(
        effects=effect.columns_id, pets=summon.columns_id, relics=held.columns_id, null_fields=[2],
    )
    reply = wire.PublicReply(body=Oneof(field="decision", value=decision), public_column_epoch=1,
                             scene_entity_columns=[effect, summon, held])
    _entity_fixture(reply, decision)
    assets = PublicAssets()
    published = decode_public_reply(reply.to_binary(), _read_struct, assets)
    assert isinstance(published, TypedDecision)
    assert published.extensions["effects"] == [{"ref": "buff", "kind": "POWER.STRENGTH_POWER", "owner": "player",
                                               "amount": 0, "stack_type": "Counter", "power_type": "Buff", "stats": []}]
    assert published.extensions["pets"] == [{"ref": "osty", "kind": "MONSTER.OSTY", "hp": 16_777_217, "max_hp": None,
                                            "hp_visibility": "numbers", "block": -2, "alive": False, "lethal_cues": []}]
    assert published.extensions["potions"] is None and published.extensions["relics"] == []
    assert published.extensions["orbs"] is None
    pet_block = next(block for block in published.retained_public_columns if block.kind == "pets")
    assert pet_block.numeric["hp"].tolist() == [16_777_217]
    assert pet_block.numeric["hp"].dtype.str == "<i4" and not pet_block.numeric["hp"].flags.writeable

    reply.scene_entity_columns.clear()
    decision.autospire.entity_columns.pets = effect.columns_id
    with pytest.raises(TypedPublicationError, match="misassigned pets"):
        decode_public_reply(reply.to_binary(), _read_struct, assets)
    decision.autospire.entity_columns.pets = summon.columns_id
    reply.public_column_epoch = 2
    with pytest.raises(TypedPublicationError, match="Unknown or misassigned"):
        decode_public_reply(reply.to_binary(), _read_struct, assets)
    assert published.diagnostic()["autospire"]["pets"][0]["hp"] == 16_777_217


def test_reward_and_choice_columns_keep_native_indices_and_card_arguments() -> None:
    family = wire.InstalledSceneEntityColumns.Family

    def mask(format_: str, *fields: int) -> bytes:
        return pack(format_, sum(1 << (number - 1) for number in fields))

    reward = wire.RewardColumns(
        ref=["gold-reward"], index=pack("<i", 0), kind=["gold"], model_id=["none"], amount=pack("<i", 0),
        enabled=b"\1", card=[""], icon_variant=[""], display_text=[""],
        presence=wire.SceneColumnPresence(known=mask("<H", 1, 2, 3, 4, 6, 7), nulls=mask("<H", 8), empty=bytes(2)),
    )
    choice = wire.ChoiceColumns(
        ref=["shop-removal"], kind=["REMOVE_CARD"], action=["remove_card"], context=["Shop"],
        event_id=[""], page_key=[""], option_key=[""], offer_kind=["service"], definition_id=[""], argument=[""],
        index=pack("<i", 2), enabled=b"\0", price=pack("<i", 16_777_217), card=[""], used=b"\0",
        title=[""], description=[""], lethal_warning=b"\0", tool=[""], cell_ref=[""],
        card_argument=[wire.DeckArgument(candidates=["deck-1", "deck-0"], minimum=1, maximum=1,
                                         allow_repeated=False, order="unordered", submission="inline")],
        presence=wire.SceneColumnPresence(
            known=mask("<I", 1, 2, 3, 4, 8, 11, 12, 13, 16, 18, 22), nulls=mask("<I", 5, 6, 7, 14),
            empty=mask("<I", 15),
        ),
    )
    entries = []
    for kind, data in ((family.REWARD, reward.to_binary()), (family.CHOICE, choice.to_binary())):
        identity = sha256(bytes((kind,)) + data).digest()
        entries.append(wire.InstalledSceneEntityColumns(columns_id=identity, family=kind, data=data))
    decision = _reward("choices")
    assert decision.autospire is not None
    decision.autospire.entity_columns = wire.SceneEntityColumns(rewards=entries[0].columns_id, choices=entries[1].columns_id)
    assets = PublicAssets()
    reply = wire.PublicReply(body=Oneof(field="decision", value=decision), public_column_epoch=1, scene_entity_columns=entries)
    _entity_fixture(reply, decision)
    typed = decode_public_reply(reply.to_binary(), _read_struct, assets)
    assert isinstance(typed, TypedDecision)
    assert typed.extensions["rewards"] == [{"ref": "gold-reward", "kind": "gold", "reward_type": "gold", "model_id": "none",
                                           "index": 0, "amount": 0, "enabled": True, "card": None}]
    after = typed.extensions["choices"][0]
    assert after["price"] == 16_777_217 and after["index"] == 2
    assert after["enabled"] is after["used"] is after["lethal_warning"] is False
    assert after["event_id"] is None and after["stats"] == [] and "definition_id" not in after
    assert after["card_argument"]["candidates"] == ["deck-1", "deck-0"]
    block = next(block for block in typed.retained_public_columns if block.kind == "choices")
    assert block.numeric["price"].tolist() == [16_777_217]
    assert not block.numeric["known"].flags.writeable
    reply.scene_entity_columns.clear()
    again = decode_public_reply(reply.to_binary(), _read_struct, assets)
    assert isinstance(again, TypedDecision) and again.retained_public_columns == typed.retained_public_columns


def test_prompt_columns_keep_bundle_members_and_distinguish_empty_or_null_alternatives() -> None:
    family = wire.InstalledSceneEntityColumns.Family
    candidates = wire.CandidateColumns(
        ref=["bundle-a"], index=pack("<i", 0), cards=[wire.CandidateCardRefs(entries=["card-z", "card-a"])],
        kind=[""], after_selected=[""], presence=wire.SceneColumnPresence(known=b"\x07", nulls=b"\0", empty=b"\0"),
    )
    alternatives = wire.CandidateColumns(presence=wire.SceneColumnPresence())
    assets = []
    for kind, data in ((family.CANDIDATE, candidates.to_binary()), (family.ALTERNATIVE, alternatives.to_binary())):
        identity = sha256(bytes((kind,)) + data).digest()
        assets.append(wire.InstalledSceneEntityColumns(columns_id=identity, family=kind, data=data))
    raw = _reward("bundle")
    raw.decision = "bundle_select"
    assert raw.autospire is not None
    raw.autospire.prompt = wire.PublicPrompt(kind="bundle_select", min_select=1, max_select=1)
    raw.autospire.entity_columns = wire.SceneEntityColumns(candidates=assets[0].columns_id, alternatives=assets[1].columns_id)
    registry = PublicAssets()
    reply = wire.PublicReply(body=Oneof(field="decision", value=raw), public_column_epoch=1, scene_entity_columns=assets)
    _entity_fixture(reply, raw)
    typed = decode_public_reply(reply.to_binary(), _read_struct, registry)
    assert isinstance(typed, TypedDecision)
    expected = {"kind": "bundle_select", "min_select": 1, "max_select": 1,
                "candidates": [{"ref": "bundle-a", "index": 0, "cards": ["card-z", "card-a"]}], "alternatives": []}
    assert typed.extensions["prompt"] == expected
    assert typed.diagnostic()["autospire"]["prompt"] == expected
    assert "candidates" not in typed.extensions and "alternatives" not in typed.extensions

    candidate_id = assets[0].columns_id
    reply.scene_entity_columns.clear()
    directory = raw.autospire.entity_columns
    assert directory is not None
    raw.autospire.entity_columns = wire.SceneEntityColumns(
        candidates=candidate_id, null_fields=[1, 2, 3, 4, 5, 9], **_number_references(directory),
    )
    changed = decode_public_reply(reply.to_binary(), _read_struct, registry)
    assert isinstance(changed, TypedDecision)
    assert changed.extensions["prompt"]["alternatives"] is None
    assert changed.retained_public_columns[0] is typed.retained_public_columns[0]
    raw.autospire.prompt = None
    with pytest.raises(TypedPublicationError, match="require their current public prompt"):
        decode_public_reply(reply.to_binary(), _read_struct, registry)


def test_scene_entity_directory_requires_inventory_presence_and_correct_phase() -> None:
    decision = _reward("directory")
    reply = wire.PublicReply(body=Oneof(field="decision", value=decision), public_column_epoch=1)
    _entity_fixture(reply, decision)
    assert decision.autospire is not None and decision.autospire.entity_columns is not None
    directory = decision.autospire.entity_columns
    family = wire.InstalledSceneEntityColumns.Family.RELIC
    data = wire.RelicColumns(presence=wire.SceneColumnPresence()).to_binary()
    directory.relics = sha256(bytes((family,)) + data).digest()
    directory.null_fields.remove(4)
    reply.scene_entity_columns.append(wire.InstalledSceneEntityColumns(columns_id=directory.relics, family=family, data=data))
    assets = PublicAssets()
    original = decode_public_reply(reply.to_binary(), _read_struct, assets)
    assert isinstance(original, TypedDecision) and original.extensions["relics"] == []

    reply.scene_entity_columns.clear()
    numbers = _number_references(directory)
    decision.autospire.entity_columns = wire.SceneEntityColumns(
        rewards=directory.rewards, choices=directory.choices, null_fields=[1, 2, 3, 5], **numbers,
    )
    with pytest.raises(TypedPublicationError, match="Missing scene entity sections: relics"):
        decode_public_reply(reply.to_binary(), _read_struct, assets)
    decision.autospire.entity_columns = wire.SceneEntityColumns(rewards=directory.rewards, null_fields=[1, 2, 3, 4, 5, 7], **numbers)
    with pytest.raises(TypedPublicationError, match="Missing known choices columns for reward_screen"):
        decode_public_reply(reply.to_binary(), _read_struct, assets)
    decision.autospire.entity_columns = wire.SceneEntityColumns(choices=directory.choices, null_fields=[1, 2, 3, 4, 5], **numbers)
    with pytest.raises(TypedPublicationError, match="Missing known rewards columns for reward_screen"):
        decode_public_reply(reply.to_binary(), _read_struct, assets)
    decision.decision = "map_select"
    with pytest.raises(TypedPublicationError, match="Unexpected choices columns for map_select"):
        decode_public_reply(reply.to_binary(), _read_struct, assets)


def test_retained_enemy_body_columns_bind_only_against_the_current_live_enemy_block() -> None:
    family = wire.InstalledSceneEntityColumns.Family.RETAINED_ENEMY_BODY
    retained = wire.RetainedEnemyBodyColumns(
        ref=["fallen-a", "fallen-b"], kind=["MONSTER.DECIMILLIPEDE_SEGMENT", "MONSTER.DECIMILLIPEDE_SEGMENT"],
        slot=["Front", ""], presence=wire.SceneColumnPresence(known=b"\x07\x03", nulls=b"\0\x04", empty=b"\0\0"),
    )
    data = retained.to_binary()
    retained_id = sha256(bytes((family,)) + data).digest()
    live = wire.EnemyColumns(refs=["active"], kinds=["MONSTER.DECIMILLIPEDE_SEGMENT"], slots=[""], hp_visibility=["numbers"],
                             hp=bytes(4), max_hp=bytes(4), block=bytes(4), presence=b"\x01", intent_ends=[0], cue_ends=[0], indices=[0])

    def frame(phase: str = "combat_play", *, queue_known: bool = True, recovered: bool = False) -> wire.PublicReply:
        raw = _reward("retained-1")
        raw.decision = phase
        if recovered:
            raw.recovered_from = "end_turn"
        assert raw.autospire is not None
        raw.autospire.empty_fields = [21] if queue_known else []
        raw.autospire.entity_columns = wire.SceneEntityColumns(retained_enemy_bodies=retained_id)
        live_id = sha256(b"autospire.enemy_columns.v1\0" + live.to_binary()).digest()
        raw.autospire.enemy_columns_id = live_id
        reply = wire.PublicReply(body=Oneof(field="decision", value=raw), public_column_epoch=1,
                                 enemy_columns=[wire.InstalledEnemyColumns(columns_id=live_id, columns=live)],
                                 scene_entity_columns=[wire.InstalledSceneEntityColumns(columns_id=retained_id, family=family, data=data)])
        _entity_fixture(reply, raw)
        return reply

    registry = PublicAssets()
    initial = decode_public_reply(frame().to_binary(), _read_struct, registry)
    assert isinstance(initial, TypedDecision)
    assert list(initial.retained_enemy_bodies()) == [
        ("fallen-a", "MONSTER.DECIMILLIPEDE_SEGMENT", "Front"), ("fallen-b", "MONSTER.DECIMILLIPEDE_SEGMENT", None),
    ]
    assert initial.diagnostic()["autospire"]["retained_enemy_bodies"] == {
        "source": "native_visible_body_v1", "bodies": [
            {"ref": "fallen-a", "kind": "MONSTER.DECIMILLIPEDE_SEGMENT", "slot": "Front"},
            {"ref": "fallen-b", "kind": "MONSTER.DECIMILLIPEDE_SEGMENT", "slot": None},
        ],
    }
    for reply in (frame("map_select"), frame(queue_known=False), frame(recovered=True)):
        with pytest.raises(TypedPublicationError, match="Invalid retained enemy body scope"):
            decode_public_reply(reply.to_binary(), _read_struct, PublicAssets())
    live.refs[0] = "fallen-a"
    successor = frame()
    successor.scene_entity_columns.clear()  # Reuse the verified older body block alongside a new live roster.
    assert successor.body is not None and successor.body.field == "decision" and successor.body.value.autospire is not None
    successor.body.value.autospire.revision = "retained-2"
    with pytest.raises(TypedPublicationError, match="still an active enemy in this revision"):
        decode_public_reply(successor.to_binary(), _read_struct, registry)


@pytest.mark.parametrize("ordered", [False, True])
@pytest.mark.parametrize("minimum", [0, 2])
def test_typed_combat_picker_binds_order_empty_submission_and_cancel(ordered: bool, minimum: int) -> None:
    raw = _reward("picker")
    assert raw.autospire is not None
    scene = raw.autospire
    raw.decision = "card_select"
    scene.empty_fields = []
    scene.legal_actions.clear()
    scene.prompt = wire.PublicPrompt(kind="card_select")
    cards = tuple(wire.PublicCard(ref=ref, zone="draw") for ref in ("m", "a", "z"))
    picker = CombatPicker(card_row=[2, 0, 1], minimum=minimum, maximum=2, hand_ui=False, ordered=ordered, cancelable=True)
    scene.combat_action_ir_v1 = CombatActionIr(picker=picker)
    bound = BoundActions.bind(Publication.from_typed(_decode(raw, enemies=wire.EnemyColumns(), cards=cards)))
    selected = CompleteAction("choose", control="submit", selected=("a", "z"))
    assert bound.route(selected, "picker") == {
        "cmd": "action", "action": "select_cards", "args": {"indices": "2,0" if ordered else "0,2"},
    }
    empty = {"cmd": "action", "action": "select_cards", "args": {"indices": ""}}
    assert bound.route(CompleteAction("choose", control="submit", selected=()), "picker") == (None if minimum else empty)
    assert bound.route(CompleteAction("choose", control="cancel"), "picker") == (empty if minimum else None)
    picker.card_row.append(99)
    with pytest.raises(ValueError, match="picker references an unknown card"):
        Publication.from_typed(_decode(raw, enemies=wire.EnemyColumns(), cards=cards))


def test_typed_parameter_columns_preserve_exact_values_and_known_false(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = _reward("parameters")
    assert raw.autospire is not None
    decimal = "1.0000000000000000000000000001"
    cards = (wire.PublicCard(
        ref="deck-0", zone="deck", kind="CARD.STRIKE_IRONCLAD", retain_this_turn=False,
        parameter_columns_v1=wire.CardParameters(
            name=["Amount"], type=["System.Decimal"], field=[0], tags=b"\0",
            target=[wire.OptionalText()], value=[wire.OptionalText(value=decimal)],
        ),
    ),)
    publication = Publication.from_typed(_decode(raw, cards=cards))
    cold = project_observation(publication.diagnostic(), model_view=True)

    def forbidden(_value: bytes) -> bytes:
        pytest.fail("typed projection must consume parameter tags as raw bytes")

    monkeypatch.setattr("autospire.typed_publication.b64encode", forbidden)
    projected = project_observation(publication, model_view=True)
    assert projected == cold
    player = projected["player"]
    fields = player["deck"]["value"]["value"]["groups"][0]["description"]
    assert fields["retain_this_turn"] == {"state": "known", "value": False}
    assert fields["parameters"]["instance_base"]["value"][0]["value"] == {
        "state": "known", "value": {"kind": "decimal", "value": decimal},
    }


def _upgrade_publication() -> tuple[wire.PublicDecision, tuple[wire.PublicCard, ...]]:
    raw = _reward("upgrade")
    assert raw.player is not None and raw.autospire is not None
    definition = "CARD.STRIKE_IRONCLAD"
    raw.player.empty_fields.remove(7)
    raw.player.deck = [wire.CardFace(upgrade_card_row=0), wire.CardFace(null_fields=[7])]
    cards = (
        wire.PublicCard(ref="deck-0", kind=definition, zone="deck", upgrade=0,
                        after_upgrade=wire.UpgradeFace(cost=0, cost_kind="fixed", description="Preview"),
                        parameter_columns_v1=wire.CardParameters()),
        wire.PublicCard(ref="deck-1", kind=definition, zone="deck", upgrade=1,
                        parameter_columns_v1=wire.CardParameters()),
    )
    return raw, cards


def test_typed_diagnostic_resolves_upgrade_from_authoritative_revision_card() -> None:
    raw, cards = _upgrade_publication()
    typed = _decode(raw, cards=cards)
    publication = Publication.from_typed(typed)
    assert "after_upgrade" not in publication.frame["player"]["deck"][0]
    assert "id" not in publication.frame["player"]["deck"][0]
    rendered = publication.diagnostic()
    first, second = rendered["player"]["deck"]
    assert first == {"id": "CARD.STRIKE_IRONCLAD", "after_upgrade": {"cost": 0, "cost_kind": "fixed", "description": "Preview"}}
    assert first["after_upgrade"] is rendered["autospire"]["cards"][0]["after_upgrade"]
    assert second["after_upgrade"] is None and "upgrade_card_row" not in second
    assert project_observation(publication, model_view=True) == project_observation(rendered, model_view=True)


@pytest.mark.parametrize("ordinal", [1, 2])
def test_typed_upgrade_reference_must_target_the_same_displayed_instance(ordinal: int) -> None:
    raw, cards = _upgrade_publication()
    assert raw.player is not None and raw.autospire is not None
    raw.player.deck[0].upgrade_card_row = ordinal
    cards[1].after_upgrade = cards[0].after_upgrade
    with pytest.raises(TypedPublicationError, match="Invalid public card upgrade reference"):
        _decode(raw, cards=cards).diagnostic()


def test_typed_upgrade_reference_must_have_authoritative_preview() -> None:
    raw, cards = _upgrade_publication()
    assert raw.autospire is not None
    cards[0].after_upgrade = None
    with pytest.raises(TypedPublicationError, match="Public card upgrade reference disagrees"):
        _decode(raw, cards=cards).diagnostic()


def test_typed_upgrade_reference_rejects_explicit_null_marker() -> None:
    raw, cards = _upgrade_publication()
    assert raw.player is not None
    raw.player.deck[0] = wire.CardFace(null_fields=[12])
    with pytest.raises(TypedPublicationError, match="Public card upgrade reference cannot be null"):
        _decode(raw, cards=cards).diagnostic()


def test_model_projection_uses_authoritative_upgrade_without_display_link_validation() -> None:
    valid, cards = _upgrade_publication()
    expected = project_observation(Publication.from_typed(_decode(valid, cards=cards)), model_view=True)
    invalid_display, cards = _upgrade_publication()
    assert invalid_display.player is not None
    invalid_display.player.deck[0].upgrade_card_row = 99
    decision = _decode(invalid_display, cards=cards)
    assert project_observation(Publication.from_typed(decision), model_view=True) == expected
    with pytest.raises(TypedPublicationError, match="Invalid public card upgrade reference"):
        decision.diagnostic()


def test_unchanged_exact_model_deck_skips_grouping_across_decisions(monkeypatch: pytest.MonkeyPatch) -> None:
    def publication(revision: str) -> Publication:
        raw, cards = _upgrade_publication()
        assert raw.autospire is not None
        raw.autospire.revision = revision
        if revision == "after":
            cards += (wire.PublicCard(ref="new-offer", kind="CARD.DEFEND_IRONCLAD", zone="offer", upgrade=0),)
        return Publication.from_typed(_decode(raw, cards=cards))

    before, after = publication("before"), publication("after")
    calls = 0
    group_key = observations._model_card_group_key

    def count(description: JSONObject, views: JSONObject) -> bytes:
        nonlocal calls
        calls += 1
        return group_key(description, views)

    monkeypatch.setattr(observations, "_model_card_group_key", count)
    prior = project_sections(before, BoundActions.bind(before), model_view=True, index_scene=True)
    assert calls == 2
    cold = project_sections(after, BoundActions.bind(after), model_view=True, index_scene=True)
    assert calls == 4
    warm = project_sections(after, BoundActions.bind(after), model_view=True, index_scene=True,
                            previous_model_deck=prior.model_deck)
    assert calls == 4
    assert warm.player["deck"] is prior.player["deck"]
    assert warm.canonical() == cold.canonical() and warm.scene_records == cold.scene_records
    assert prior.scene_records is not None and warm.scene_records is not None
    archive_prior = transitions.PolicyTransitionFrame(SceneRecords.from_observation(prior.canonical()))
    archive_after = transitions.PolicyTransitionFrame(SceneRecords.from_observation(warm.canonical()))

    def reject_serialization(_value: JSONValue) -> bytes:
        pytest.fail("Typed deck group identity should come from the projection")

    monkeypatch.setattr(transitions, "canonical_json", reject_serialization)
    native_prior = transitions.PolicyTransitionFrame(prior.scene_records)
    native_after = transitions.PolicyTransitionFrame(warm.scene_records)
    assert native_prior == archive_prior and native_after == archive_after
    assert transitions.transition_records(native_prior, archive_after) == transitions.transition_records(
        archive_prior, native_after,
    )


def test_typed_combat_group_identities_match_archived_piles(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = _reward("combat-piles")
    assert raw.autospire is not None
    raw.decision = "card_select"
    raw.autospire.empty_fields = []
    raw.autospire.legal_actions.clear()
    raw.autospire.prompt = wire.PublicPrompt(kind="card_select")
    raw.autospire.combat_action_ir_v1 = CombatActionIr(picker=CombatPicker(
        card_row=[0], minimum=1, maximum=1, hand_ui=False, ordered=False, cancelable=True,
    ))
    raw.autospire.combat_pile_inspection = "available"
    zones = ("draw", "discard", "exhaust")
    cards = tuple(wire.PublicCard(ref=zone, zone=zone, kind="CARD.STRIKE", rarity="Basic") for zone in zones)
    publication = Publication.from_typed(_decode(raw, enemies=wire.EnemyColumns(), cards=cards))
    sections = project_sections(publication, BoundActions.bind(publication), model_view=True, index_scene=True)
    assert sections.scene_records is not None
    archive = transitions.PolicyTransitionFrame(SceneRecords.from_observation(sections.canonical()))

    def reject_serialization(_value: JSONValue) -> bytes:
        pytest.fail("Typed pile group identity should come from the projection")

    monkeypatch.setattr(transitions, "canonical_json", reject_serialization)
    native = transitions.PolicyTransitionFrame(sections.scene_records)
    assert native == archive
    identities = {row.card_group_identity for row in native.scene.entities if row.address.collection in zones}
    assert None not in identities and len(identities) == len(zones)


@pytest.mark.parametrize("change", ["asset", "order", "explicit_null", "missing_display", "embedded_preview", "catalog"])
def test_model_deck_recomputes_when_inputs_change(change: str, monkeypatch: pytest.MonkeyPatch) -> None:
    raw, cards = _upgrade_publication()
    changed, current = _upgrade_publication()
    assert changed.autospire is not None and changed.player is not None
    changed.autospire.revision = "new-deck-input"
    canonical: dict[str, JSONObject] = {}
    if change == "asset":
        current[1].upgrade = 2
    elif change == "order":
        changed.player.deck.reverse()
        current = tuple(reversed(current))
    elif change == "explicit_null":
        changed.player.deck[1].null_fields.clear()
    elif change == "missing_display":
        changed.player.deck.clear()
    elif change == "embedded_preview":
        changed.player.deck[1] = wire.CardFace(after_upgrade=wire.UpgradeFace(cost=7, cost_kind="fixed"))
    else:
        for card in (cards[0], current[0]):
            card.parameter_columns_v1 = wire.CardParameters(
                name=["Power"], type=["System.Int32"], field=[0], tags=b"\1",
                target=[wire.OptionalText()], value=[wire.OptionalText(value="1")],
            )
        canonical["CARD.STRIKE_IRONCLAD"] = {"value": [
            public_parameter("sts2.dynamic_vars", "Power", "System.Int32", "canonical", "known", "number", "1"),
        ]}

    before = Publication.from_typed(_decode(raw, cards=cards))
    after = Publication.from_typed(_decode(changed, cards=current))
    prior = project_sections(before, BoundActions.bind(before), model_view=True)
    binding = BoundActions.bind(after)
    expected = project_sections(after, binding, canonical_card_parameters=canonical or None, model_view=True)
    assert expected.player["deck"] != prior.player["deck"]

    calls = 0
    group_key = observations._model_card_group_key

    def count(description: JSONObject, views: JSONObject) -> bytes:
        nonlocal calls
        calls += 1
        return group_key(description, views)

    monkeypatch.setattr(observations, "_model_card_group_key", count)
    warm = project_sections(after, binding, canonical_card_parameters=canonical or None, model_view=True,
                            previous_model_deck=prior.model_deck)
    assert calls == len(current)
    assert warm.canonical() == expected.canonical()
def test_typed_inventory_model_reads_shared_columns_without_wire_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    from autospire.mlx_model.inputs import EntityColumnSource
    from autospire.typed_publication import _CardColumns, _SceneEntityColumns

    def snapshot(
        revision: str, assets: PublicAssets, *, install: bool = True, counter: int = 16_777_217,
    ) -> TypedDecision:
        decision = _reward(revision)
        assert decision.autospire is not None
        inventory = wire.RelicColumns(
            ref=["known-relic", "unchanged-relic"], kind=["RELIC.BURNING_BLOOD", "RELIC.ANCHOR"],
            status=["Normal", "Normal"], counter=pack("<2i", counter, 0), wax=bytes(2), melted=bytes(2),
            presence=wire.SceneColumnPresence(known=b"\x47\x47", nulls=bytes(2), empty=bytes(2)),
        )
        reply = wire.PublicReply(body=Oneof(field="decision", value=decision), public_column_epoch=1)
        identity = _install_scene_asset(reply, wire.InstalledSceneEntityColumns.Family.RELIC, inventory.to_binary())
        decision.autospire.entity_columns = wire.SceneEntityColumns(relics=identity)
        _card_fixture(reply, decision, (wire.PublicCard(ref="deck-0", zone="deck", kind="CARD.STRIKE"),))
        if not install:
            reply.card_columns.clear()
            reply.card_definitions.clear()
            reply.scene_entity_columns = [item for item in reply.scene_entity_columns
                                          if item.columns_id == identity and counter != 16_777_217]
        body = decode_public_reply(reply.to_binary(), _read_struct, assets)
        assert isinstance(body, TypedDecision)
        return body

    diagnostic = Publication.from_frame(snapshot("comparison", PublicAssets()).diagnostic())
    expected = project_sections(diagnostic, BoundActions.bind(diagnostic), model_view=True, index_scene=True)
    assets = PublicAssets()
    active = snapshot("before", assets)
    repeated = snapshot("after", assets, install=False)
    changed = snapshot("changed", assets, install=False, counter=16_777_218)
    original = _SceneEntityColumns.rows

    def no_relic_rows(columns: _SceneEntityColumns) -> list[JSONValue]:
        assert columns.family.section != "relics", "Model projection reconstructed raw relic rows"
        return original(columns)

    monkeypatch.setattr(_SceneEntityColumns, "rows", no_relic_rows)

    def no_card_rows(_columns: _CardColumns, *, diagnostic: bool = False) -> list[JSONValue]:
        pytest.fail("Model projection reconstructed raw card rows")

    monkeypatch.setattr(_CardColumns, "rows", no_card_rows)

    first = Publication.from_typed(active)
    second = Publication.from_typed(repeated)
    before = project_sections(first, BoundActions.bind(first), model_view=True, index_scene=True)
    after = project_sections(second, BoundActions.bind(second), model_view=True, index_scene=True)
    assert before.canonical() == after.canonical() == expected.canonical()
    assert before.scene_records is not None and after.scene_records is not None
    assert expected.scene_records is not None
    assert before.scene_records.entities == after.scene_records.entities == expected.scene_records.entities
    left = next(row.record for row in before.scene_records.entities if row.record.kind == "relic")
    right = next(row.record for row in after.scene_records.entities if row.record.kind == "relic")
    assert isinstance(left.column_source, EntityColumnSource) and isinstance(right.column_source, EntityColumnSource)
    assert left.column_source.block is right.column_source.block
    assert left.fields is right.fields
    assert left.fields["counter"] == {"state": "known", "value": 16_777_217}

    updated = Publication.from_typed(changed)
    projected = project_sections(updated, BoundActions.bind(updated), model_view=True, index_scene=True)
    assert projected.scene_records is not None
    before_keys = [key for entity, (key, _) in
                   zip(before.scene_records.entities, before.scene_records.keyed_features(), strict=True)
                   if entity.record.kind == "relic"]
    after_keys = [key for entity, (key, _) in
                  zip(projected.scene_records.entities, projected.scene_records.keyed_features(), strict=True)
                  if entity.record.kind == "relic"]
    expected_keys = [key for entity, (key, _) in
                     zip(expected.scene_records.entities, expected.scene_records.keyed_features(), strict=True)
                     if entity.record.kind == "relic"]
    assert before_keys == expected_keys
    assert before_keys[0] != after_keys[0] and before_keys[1] == after_keys[1]
