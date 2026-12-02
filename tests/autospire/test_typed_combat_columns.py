from hashlib import sha256
from struct import pack

import pytest
from protobuf import Message, Oneof

from autospire import public_decision_pb as wire
from autospire.actions import (
    ActionContractError,
    BoundActions,
    CompleteAction,
    IncompleteActionDomain,
)
from autospire.combat_action_pb import CombatActionIr, CombatPicker
from autospire.engine.transport import _read_struct
from autospire.json_types import JSONValue
from autospire.publication import Publication, PublicationError
from autospire.typed_publication import (
    PublicAssets,
    TypedDecision,
    _Fields,
    _SceneEntityColumns,
    decode_public_reply,
)

Move = CombatActionIr.Move
Family = wire.InstalledSceneEntityColumns.Family


def _install(reply: wire.PublicReply, kind: wire.InstalledSceneEntityColumns.Family, columns: Message) -> bytes:
    data = columns.to_binary()
    identity = sha256(bytes((kind,)) + data).digest()
    reply.scene_entity_columns.append(wire.InstalledSceneEntityColumns(columns_id=identity, family=kind, data=data))
    return identity


def _reply(phase: str, scene: wire.PublicScene) -> tuple[wire.PublicReply, wire.SceneEntityColumns]:
    raw = wire.PublicDecision(decision=phase, autospire=scene)
    reply = wire.PublicReply(body=Oneof(field="decision", value=raw), public_column_epoch=1)
    directory = wire.SceneEntityColumns(
        null_fields=[1, 2, 3, 4, 5],
        player_numbers=_install(reply, Family.PLAYER_NUMBERS, wire.PlayerNumberColumns(values=bytes(20))),
        combat_numbers=_install(reply, Family.COMBAT_NUMBERS, wire.CombatNumberColumns(values=bytes(32))),
        scene_numbers=_install(reply, Family.SCENE_NUMBERS, wire.SceneNumberColumns(values=bytes(16))),
    )
    scene.entity_columns = directory
    return reply, directory


def _decode(reply: wire.PublicReply) -> TypedDecision:
    decoded = decode_public_reply(reply.to_binary(), _read_struct, PublicAssets())
    assert isinstance(decoded, TypedDecision)
    return decoded


def _install_cards(
    reply: wire.PublicReply, scene: wire.PublicScene, cards: tuple[tuple[str, str, int | None], ...],
) -> None:
    definition = wire.CardDefinition(kind="CARD.STRIKE_IRONCLAD")
    identity = sha256(b"autospire.card_definition.v1\0" + definition.to_binary()).digest()
    reply.card_definitions.append(wire.InstalledCardDefinition(definition_id=identity, definition=definition))

    def block(selected: list[tuple[str, str, int | None]]) -> bytes:
        size = len(selected)
        columns = wire.CardColumns(
            refs=[ref for ref, _, _ in selected], zones=[zone for _, zone, _ in selected],
            definition_ids=[identity] if size else [], definition_rows=[0] * size,
            indices=b"".join(pack("<i", index if index is not None else 0) for _, _, index in selected),
            upgrades=bytes(4 * size), costs=bytes(4 * size), star_costs=bytes(4 * size), replay_counts=bytes(4 * size),
            known=b"".join(pack("<H", index is not None) for _, _, index in selected), nulls=bytes(2 * size),
            flags=bytes(size), details=[wire.CardDetail(parameter_columns_v1=wire.CardParameters()) for _ in selected],
        )
        data = columns.to_binary()
        key = sha256(b"autospire.card_columns.v1\0" + data).digest()
        reply.card_columns.append(wire.InstalledCardColumns(columns_id=key, data=data))
        return key

    scene.card_columns = wire.CardSceneColumns(deck_id=block([row for row in cards if row[1] == "deck"]),
                                              current_id=block([row for row in cards if row[1] != "deck"]))


def _typed_combat(
    message: CombatActionIr, *, picker: bool = False, hand_index: int | None = 2,
    has_cards: bool = True, has_enemies: bool = True, has_potions: bool = True,
) -> TypedDecision:
    scene = wire.PublicScene(
        schema=Publication.schema, action_ir_schema=Publication.action_ir_schema, revision="combat-r1",
        card_parameter_format="columns_v1", combat_action_ir_v1=message,
    )
    if picker:
        scene.prompt = wire.PublicPrompt(kind="card_select")
    reply, directory = _reply("card_select" if picker else "combat_play", scene)
    if has_potions:
        directory.null_fields.remove(2)
        directory.potions = _install(reply, Family.POTION, wire.PotionColumns(
            ref=["bottle"], kind=[""], target_type=[""], usage=[""], index=pack("<i", 3), slot=pack("<i", 1),
            presence=wire.SceneColumnPresence(known=b"\x0d", nulls=b"\0", empty=b"\0"),
        ))

    if has_enemies:
        enemies = wire.EnemyColumns(
            refs=["enemy"], indices=[4], kinds=[""], slots=[""], hp_visibility=["unknown"], hp=bytes(4),
            max_hp=bytes(4), block=bytes(4), presence=b"\0", intent_ends=[0], cue_ends=[0],
        )
        identity = sha256(b"autospire.enemy_columns.v1\0" + enemies.to_binary()).digest()
        scene.enemy_columns_id = identity
        scene.card_ref_scope = "combat_decision_v1"
        reply.enemy_columns.append(wire.InstalledEnemyColumns(columns_id=identity, columns=enemies))

    if has_cards:
        _install_cards(reply, scene, (("deck", "deck", 9), ("hand", "hand", hand_index)))

    return _decode(reply)


@pytest.mark.parametrize("picker", (False, True))
def test_combat_domain_uses_authoritative_columns_without_public_rows(
    picker: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    if picker:
        message = CombatActionIr(picker=CombatPicker(
            card_row=[1, 0], minimum=0, maximum=2, cancelable=True, hand_ui=False, ordered=True,
        ))
    else:
        message = CombatActionIr(move=[Move.PLAY_CARD, Move.USE_POTION, Move.DISCARD_POTION, Move.END_TURN],
                                 source=[2, 3, 3, -1], target=[4, 4, -1, -1])
    typed = _typed_combat(message, picker=picker)
    item = _Fields.__getitem__

    def guarded(self: _Fields, key: str) -> JSONValue:
        if key in {"cards", "enemies", "potions"}:
            pytest.fail(f"Combat binding materialized the public {key} rows")
        return item(self, key)

    with monkeypatch.context() as patch:
        patch.setattr(_Fields, "__getitem__", guarded)
        publication = Publication.from_typed(typed)
        bound = BoundActions.bind(publication)

    domain = publication.combat_domain
    assert domain is not None
    assert domain == Publication(typed.diagnostic()).combat_domain
    if picker:
        assert [(candidate.ref, candidate.index) for candidate in domain.candidates] == [("hand", 0), ("deck", 1)]
        assert domain.picker_fields is not None and domain.picker_fields["selection_order"] == "ordered"
        action = CompleteAction("choose", selected=("deck", "hand"), control="submit")
        assert bound.route(action, "combat-r1") == {"cmd": "action", "action": "select_cards", "args": {"indices": "1,0"}}
        assert bound.route(action, "combat-r0") is None
    else:
        assert [(move.source, move.target) for move in domain.moves] == [
            ("hand", "enemy"), ("bottle", "enemy"), ("bottle", None), (None, None),
        ]


@pytest.mark.parametrize(("source", "target", "error"), (
    (9, 4, "unknown source"), (2, 99, "invalid target"),
))
def test_typed_combat_rejects_endpoints_outside_the_current_columns(source: int, target: int, error: str) -> None:
    typed = _typed_combat(CombatActionIr(move=[Move.PLAY_CARD, Move.END_TURN], source=[source, -1], target=[target, -1]))
    with pytest.raises(PublicationError, match=error):
        Publication.from_typed(typed)


def test_typed_picker_rejects_unknown_card_ordinal() -> None:
    typed = _typed_combat(CombatActionIr(picker=CombatPicker(
        card_row=[2], minimum=0, maximum=1, cancelable=False, hand_ui=False, ordered=False,
    )), picker=True)
    with pytest.raises(PublicationError, match="combat picker references an unknown card"):
        Publication.from_typed(typed)


@pytest.mark.parametrize(("missing", "error"), (
    ("cards", "lacks its card table"), ("enemies", "outside a public combat decision"),
    ("potions", "lacks its entity table"), ("hand_index", "invalid or duplicate combat entity index"),
))
def test_typed_combat_rejects_missing_endpoint_tables_and_index(missing: str, error: str) -> None:
    message = CombatActionIr(move=[Move.END_TURN], source=[-1], target=[-1])
    typed = _typed_combat(message, has_cards=missing != "cards", has_enemies=missing != "enemies",
                          has_potions=missing != "potions", hand_index=None if missing == "hand_index" else 2)
    with pytest.raises(PublicationError, match=error):
        Publication.from_typed(typed)


@pytest.mark.parametrize("has_claim", (False, True))
def test_typed_reward_binds_and_checks_coverage_without_materializing_rows(
    has_claim: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    scene = wire.PublicScene(
        schema=Publication.schema, action_ir_schema=Publication.action_ir_schema, revision="reward-r1",
        card_parameter_format="columns_v1", legal_actions=[wire.LegalMove(
            command=wire.PublicCommand(action="leave_rewards", args=wire.MoveArguments()), empty_fields=[2],
        )],
    )
    if has_claim:
        scene.legal_actions.insert(0, wire.LegalMove(
            command=wire.PublicCommand(action="take_reward", args=wire.MoveArguments(reward_index=4)),
            parameters=[wire.MoveParameter(role="reward", argument=Oneof(field="ref", value="gold"))],
        ))
    reply, directory = _reply("reward_screen", scene)
    directory.rewards = _install(reply, Family.REWARD, wire.RewardColumns(
        ref=["gold"], index=pack("<i", 4), kind=["gold"], model_id=[""], amount=bytes(4),
        enabled=b"\x01", card=[""], icon_variant=[""], display_text=[""],
        presence=wire.SceneColumnPresence(known=pack("<H", 0b1000111), nulls=bytes(2), empty=bytes(2)),
    ))
    directory.choices = _install(reply, Family.CHOICE, wire.ChoiceColumns(presence=wire.SceneColumnPresence()))
    typed = _decode(reply)
    item = _Fields.__getitem__

    def guarded(self: _Fields, key: str) -> JSONValue:
        if key == "rewards":
            pytest.fail("Reward binding materialized public reward rows")
        return item(self, key)

    with monkeypatch.context() as patch:
        patch.setattr(_Fields, "__getitem__", guarded)
        publication = Publication.from_typed(typed)
        if has_claim:
            bound = BoundActions.bind(publication)
            claim = CompleteAction("take_reward", reward="gold")
            assert bound.route(claim, "reward-r1") == {"cmd": "action", "action": "take_reward", "args": {"reward_index": 4}}
        else:
            with pytest.raises(IncompleteActionDomain, match="missing_take_reward_route for gold"):
                BoundActions.bind(publication)


@pytest.mark.parametrize(("count", "failure"), (
    (4, None), (3, "invalid native transform selection source"), (None, "invalid pending card selection contract"),
))
def test_typed_pending_selection_uses_prompt_header_and_candidate_columns(
    count: int | None, failure: str | None, monkeypatch: pytest.MonkeyPatch,
) -> None:
    scene = wire.PublicScene(
        schema=Publication.schema, action_ir_schema=Publication.action_ir_schema, revision="darv-r1",
        card_parameter_format="columns_v1", empty_fields=[8], prompt=wire.PublicPrompt(
            kind="card_select", source="DARV.pages.INITIAL.options.ASTROLABE", transform_source="RELIC.ASTROLABE",
            min_select=3, max_select=3, cancelable=False, parameter_role="selected", selection_ui="grid",
            selection_order_schema="autospire-selection-order-v3", selection_order="ordered", allow_repeated=False,
        ),
    )
    reply, directory = _reply("card_select", scene)
    _install_cards(reply, scene, tuple((ref, "deck", index) for index, ref in enumerate(("a", "b", "c", "d"))))
    if count is not None:
        directory.candidates = _install(reply, Family.CANDIDATE, wire.CandidateColumns(
            ref=["c", "a", "b", "d"][:count], index=pack(f"<{count}i", *range(count)),
            kind=[""] * count, after_selected=[""] * count,
            presence=wire.SceneColumnPresence(known=b"\x03" * count, nulls=bytes(count), empty=bytes(count)),
        ))
    typed = _decode(reply)

    def forbidden(_columns: _SceneEntityColumns) -> list[JSONValue]:
        pytest.fail("Selection binding materialized prompt candidate rows")

    with monkeypatch.context() as patch:
        patch.setattr(_SceneEntityColumns, "rows", forbidden)
        publication = Publication.from_typed(typed)
        if failure is not None:
            with pytest.raises(ActionContractError, match=failure):
                BoundActions.bind(publication)
            return
        bound = BoundActions.bind(publication)

    action = CompleteAction("choose", selected=("d", "c", "a"), control="submit")
    command = {"cmd": "action", "action": "select_cards", "args": {"indices": "3,0,1"}}
    assert bound.route(action, "darv-r1") == command
    assert BoundActions.bind(Publication(typed.diagnostic())).route(action, "darv-r1") == command
