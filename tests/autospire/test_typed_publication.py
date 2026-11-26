from dataclasses import replace

import pytest
from protobuf import Oneof

from autospire import public_decision_pb as wire
from autospire.actions import BoundActions, CompleteAction
from autospire.combat_action_pb import CombatActionIr, CombatPicker
from autospire.mlx_model.inputs import SceneRecords
from autospire.observation import project_observation, project_sections
from autospire.publication import AdvanceReceipt, AdvanceStop, Publication
from autospire.transport import _read_struct, _write_struct
from autospire.typed_publication import (
    MapLayouts,
    TypedAdvance,
    TypedDecision,
    TypedPublicationError,
    _layout_digest,
    decode_public_reply,
)


def _reward(revision: str) -> wire.PublicDecision:
    return wire.PublicDecision(
        decision="reward_screen", context=wire.PublicContext(act=1, ascension=0),
        player=wire.PublicPlayer(hp=0, max_hp=50, null_fields=[5], empty_fields=[7]),
        autospire=wire.PublicScene(
            schema=Publication.schema, action_ir_schema=Publication.action_ir_schema, revision=revision,
            character="CHARACTER.IRONCLAD", card_parameter_format="columns_v1", empty_fields=[5, 32],
            legal_actions=[wire.LegalMove(
                command=wire.PublicCommand(action="leave_rewards", args=wire.MoveArguments()), empty_fields=[2],
            )],
        ),
    )


def _decode(decision: wire.PublicDecision, maps: MapLayouts | None = None) -> TypedDecision:
    message = wire.PublicReply(body=Oneof(field="decision", value=decision))
    body = decode_public_reply(message.to_binary(), _read_struct, maps if maps is not None else MapLayouts())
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


def test_typed_advance_uses_ordered_revision_owned_successors_and_progress() -> None:
    before = Publication.from_typed(_decode(_reward("before")))
    terminal = _reward("after")
    assert terminal.autospire is not None
    terminal.autospire.legal_actions.clear()
    terminal.autospire.empty_fields.append(8)
    terminal.decision, terminal.victory, terminal.outcome_source = "game_over", False, "player_death_completed"
    advance = wire.PublicAdvance(version=2, start_revision="before", stop="terminal", steps=[wire.DecisionStep(
        command=wire.PublicCommand(action="leave_rewards", args=wire.MoveArguments()), after=terminal, completed=True,
        execution_progress=wire.ExecutionProgress(change=Oneof(field="zero", value=wire.EmptyFact())),
    )])
    payload = wire.PublicReply(body=Oneof(field="advance", value=advance)).to_binary()
    parsed = decode_public_reply(payload, _read_struct, MapLayouts())
    assert isinstance(parsed, TypedAdvance)
    submitted = {"cmd": "advance", "revision": "before", "max_steps": 2}
    receipt = AdvanceReceipt.parse(before, parsed, submitted)
    assert receipt.stop is AdvanceStop.TERMINAL
    assert receipt.final.revision == "after" and receipt.final.frame["victory"] is False
    assert receipt.transitions[0].evidence.progress.value == {
        "state": "known", "value": {"floors_by_act": [0, 0, 0], "bosses_by_act": [0, 0, 0]},
    }
    assert AdvanceReceipt.parse(Publication(before.diagnostic()), parsed.diagnostic(), submitted).final.is_terminal
    assert receipt.transitions[0].before is before
    with pytest.raises(ValueError, match="Invalid CLI advance receipt"):
        AdvanceReceipt.parse(before, replace(parsed, start_revision="wrong"), submitted)


def test_typed_map_reuses_verified_static_layout_and_preserves_visit_order() -> None:
    layout = wire.MapLayout(nodes=[wire.MapNode(ref="n0", kind="Ancient", children=["n1"]),
                                        wire.MapNode(ref="n1", kind="Monster", row=1, col=1)])
    first, last = _reward("first"), _reward("last")
    assert first.autospire is not None and last.autospire is not None
    identity = _layout_digest(layout)
    first.autospire.map = wire.PublicMap(layout_id=identity, layout=layout, visited=[0], current=0)
    last.autospire.map = wire.PublicMap(layout_id=identity, visited=[1, 0], current=1)
    maps = MapLayouts()
    a = project_observation(Publication.from_typed(_decode(first, maps)), model_view=True)["scene"]
    b = project_observation(Publication.from_typed(_decode(last, maps)), model_view=True)["scene"]
    assert isinstance(a, dict) and isinstance(b, dict)
    a_map = a["map"]["value"]
    b_map = b["map"]["value"]
    assert a_map["layout"] is b_map["layout"]
    assert b_map["visited"]["value"] == [{"row": 0, "col": 0}, {"row": 1, "col": 1}]
    with pytest.raises(TypedPublicationError, match="Unresolved public map layout"):
        _decode(last)
    first.autospire.map.layout_id = b"0" * 32
    with pytest.raises(TypedPublicationError, match="map layout identity mismatch"):
        _decode(first)


def test_typed_empty_map_is_unpublished_outside_map_selection() -> None:
    raw = _reward("empty-map")
    assert raw.autospire is not None
    layout = wire.MapLayout()
    identity = _layout_digest(layout)
    raw.autospire.map = wire.PublicMap(layout_id=identity)
    maps = MapLayouts()
    reply = wire.PublicReply(body=Oneof(field="decision", value=raw), layouts=[
        wire.InstalledMap(layout_id=identity, layout=layout),
    ])
    decoded = decode_public_reply(reply.to_binary(), _read_struct, maps)
    assert isinstance(decoded, TypedDecision)
    diagnostic = decoded.diagnostic()
    assert diagnostic["autospire"]["map"] == []
    for decision in (decoded, _decode(raw, maps)):
        projected = project_observation(Publication.from_typed(decision), model_view=True)
        assert projected == project_observation(diagnostic, model_view=True)
        assert projected["scene"]["map"] == {"state": "not_provided"}

    raw.decision = "map_select"
    publication = Publication.from_typed(_decode(raw, maps))
    binding = BoundActions(publication.revision, None, {"type": "map"})
    with pytest.raises(ValueError, match="map decision has no known map"):
        project_observation(publication, binding, model_view=True)


@pytest.mark.parametrize("field", ["visited", "current", "quest_markers"])
def test_typed_empty_map_rejects_node_indices(field: str) -> None:
    raw = _reward("empty-map")
    assert raw.autospire is not None
    layout = wire.MapLayout()
    state = wire.PublicMap(layout_id=_layout_digest(layout), layout=layout)
    setattr(state, field, 0 if field == "current" else [0])
    raw.autospire.map = state
    with pytest.raises(TypedPublicationError, match="Invalid .*map node ind(ex|ices)"):
        _decode(raw)


def test_typed_reply_rejects_conflicting_presence_and_struct_decisions() -> None:
    decision = _reward("1")
    assert decision.autospire is not None
    decision.autospire.null_fields.append(3)
    with pytest.raises(TypedPublicationError, match="Conflicting or unknown null"):
        _decode(decision)
    payload = wire.PublicReply(body=Oneof(field="control", value=_write_struct({"type": "decision"}))).to_binary()
    with pytest.raises(TypedPublicationError, match="typed reply branch"):
        decode_public_reply(payload, _read_struct, MapLayouts())


@pytest.mark.parametrize("ordered", [False, True])
@pytest.mark.parametrize("minimum", [0, 2])
def test_typed_combat_picker_binds_order_empty_submission_and_cancel(ordered: bool, minimum: int) -> None:
    raw = _reward("picker")
    assert raw.autospire is not None
    scene = raw.autospire
    raw.decision = "card_select"
    scene.empty_fields = [6]
    scene.legal_actions.clear()
    scene.prompt = wire.PublicPrompt(kind="card_select")
    scene.cards = [wire.PublicCard(ref=ref, zone="draw") for ref in ("m", "a", "z")]
    picker = CombatPicker(card_row=[2, 0, 1], minimum=minimum, maximum=2, hand_ui=False, ordered=ordered, cancelable=True)
    scene.combat_action_ir_v1 = CombatActionIr(picker=picker)
    bound = BoundActions.bind(Publication.from_typed(_decode(raw)))
    selected = CompleteAction("choose", control="submit", selected=("a", "z"))
    assert bound.route(selected, "picker") == {
        "cmd": "action", "action": "select_cards", "args": {"indices": "2,0" if ordered else "0,2"},
    }
    empty = {"cmd": "action", "action": "select_cards", "args": {"indices": ""}}
    assert bound.route(CompleteAction("choose", control="submit", selected=()), "picker") == (None if minimum else empty)
    assert bound.route(CompleteAction("choose", control="cancel"), "picker") == (empty if minimum else None)
    picker.card_row.append(99)
    with pytest.raises(ValueError, match="picker references an unknown card"):
        Publication.from_typed(_decode(raw))


def test_typed_parameter_columns_preserve_exact_values_and_known_false(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = _reward("parameters")
    assert raw.autospire is not None
    raw.autospire.empty_fields.remove(5)
    decimal = "1.0000000000000000000000000001"
    raw.autospire.cards = [wire.PublicCard(
        ref="deck-0", zone="deck", kind="CARD.STRIKE_IRONCLAD", retain_this_turn=False,
        parameter_columns_v1=wire.CardParameters(
            name=["Amount"], type=["System.Decimal"], field=[0], tags=b"\0",
            target=[wire.OptionalText()], value=[wire.OptionalText(value=decimal)],
        ),
    )]
    publication = Publication.from_typed(_decode(raw))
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


def _upgrade_publication() -> wire.PublicDecision:
    raw = _reward("upgrade")
    assert raw.player is not None and raw.autospire is not None
    definition = "CARD.STRIKE_IRONCLAD"
    raw.player.empty_fields.remove(7)
    raw.player.deck = [wire.CardFace(id=definition, upgrade_card_row=0), wire.CardFace(id=definition, null_fields=[7])]
    raw.autospire.empty_fields.remove(5)
    raw.autospire.cards = [
        wire.PublicCard(ref="deck-0", kind=definition, zone="deck", upgrade=0,
                        after_upgrade=wire.UpgradeFace(cost=0, cost_kind="fixed", description="Preview"),
                        parameter_columns_v1=wire.CardParameters()),
        wire.PublicCard(ref="deck-1", kind=definition, zone="deck", upgrade=1,
                        parameter_columns_v1=wire.CardParameters()),
    ]
    return raw


def test_typed_diagnostic_resolves_upgrade_from_authoritative_revision_card() -> None:
    typed = _decode(_upgrade_publication())
    publication = Publication.from_typed(typed)
    assert "after_upgrade" not in publication.frame["player"]["deck"][0]
    rendered = publication.diagnostic()
    first, second = rendered["player"]["deck"]
    assert first == {"id": "CARD.STRIKE_IRONCLAD", "after_upgrade": {"cost": 0, "cost_kind": "fixed", "description": "Preview"}}
    assert first["after_upgrade"] is rendered["autospire"]["cards"][0]["after_upgrade"]
    assert second["after_upgrade"] is None and "upgrade_card_row" not in second
    assert project_observation(publication, model_view=True) == project_observation(rendered, model_view=True)


@pytest.mark.parametrize("ordinal", [1, 2])
def test_typed_upgrade_reference_must_target_the_same_displayed_instance(ordinal: int) -> None:
    raw = _upgrade_publication()
    assert raw.player is not None and raw.autospire is not None
    raw.player.deck[0].upgrade_card_row = ordinal
    raw.autospire.cards[1].after_upgrade = raw.autospire.cards[0].after_upgrade
    with pytest.raises(TypedPublicationError, match="Invalid public card upgrade reference"):
        _decode(raw).diagnostic()


def test_typed_upgrade_reference_must_have_authoritative_preview() -> None:
    raw = _upgrade_publication()
    assert raw.autospire is not None
    raw.autospire.cards[0].after_upgrade = None
    with pytest.raises(TypedPublicationError, match="Public card upgrade reference disagrees"):
        _decode(raw).diagnostic()


def test_typed_upgrade_reference_rejects_explicit_null_marker() -> None:
    raw = _upgrade_publication()
    assert raw.player is not None
    raw.player.deck[0] = wire.CardFace(id="CARD.STRIKE_IRONCLAD", null_fields=[12])
    with pytest.raises(TypedPublicationError, match="Public card upgrade reference cannot be null"):
        _decode(raw).diagnostic()


def test_model_projection_uses_authoritative_upgrade_without_display_link_validation() -> None:
    valid = _upgrade_publication()
    expected = project_observation(Publication.from_typed(_decode(valid)), model_view=True)
    invalid_display = _upgrade_publication()
    assert invalid_display.player is not None
    invalid_display.player.deck[0].upgrade_card_row = 99
    decision = _decode(invalid_display)
    assert project_observation(Publication.from_typed(decision), model_view=True) == expected
    with pytest.raises(TypedPublicationError, match="Invalid public card upgrade reference"):
        decision.diagnostic()
