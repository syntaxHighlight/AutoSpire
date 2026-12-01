import pytest

from autospire.actions import ActionRoot, ActionSpace, CompleteAction
from autospire.history import (
    ActionSubmission,
    DecisionRef,
    DecisionSnapshot,
    PolicyHistory,
    SessionResult,
    SessionStatus,
)
from autospire.json_types import JSONObject, JSONValue
from autospire.mlx_model.inputs import EntityAddress, EntityRecord, SceneRecords, known
from autospire.mlx_model.transitions import (
    CollectionChange,
    CombatLabelCoverage,
    DifferenceSymbol,
    EntityChange,
    PolicyTrainingStep,
    prepare_settled_history,
    transition_records,
)
from autospire.publication import ArchiveContinuity, ExecutionEvidence, NativeProgress


def _observation(
    *, enemies: list[JSONObject] | None = None, hand: list[JSONObject] | None = None,
    play: list[JSONObject] | None = None,
) -> JSONObject:
    return {
        "player": {"combat": known({"hand": known([*(hand or ())]), "play": known([*(play or ())])})},
        "scene": {"type": "combat", "battle": known({"enemies": known([*(enemies or ())])})},
    }


def _battle(*enemies: JSONObject) -> SceneRecords:
    return SceneRecords.from_observation(_observation(enemies=list(enemies)))


def _enemy(key: str, hp: JSONValue, block: int = 0) -> JSONObject:
    return {
        "key": key, "definition": known("MONSTER.A"), "hp": hp, "block": known(block),
        "max_hp": known(20), "powers": known([]),
    }


def _card(key: str, amount: JSONValue, *, cost_kind: str = "fixed", can_play: bool = True) -> JSONObject:
    return {
        "key": key, "description": {
            "definition": known("CARD.A"), "cost": {"kind": known(cost_kind), "amount": amount},
            "can_play": known(can_play),
        },
    }


def test_reordered_enemies_use_proven_pairs_and_removals_for_targets() -> None:
    before = _battle(
        _enemy("prior-0", known(6)), _enemy("prior-1", known(18)),
        _enemy("prior-2", known(2)), _enemy("same-alias", known(10)),
    )
    after = _battle(
        _enemy("after-0", known(12), 2), _enemy("after-1", {"state": "unknown"}, 4),
        _enemy("same-alias", known(10)),
    )
    proof = ArchiveContinuity(enemy_pairs=((0, 1), (1, 0)), removed_enemies=(2,))
    result = transition_records(before, after, proof)
    first, second, removed, unproven = (EntityAddress("enemies", i) for i in range(4))
    assert result.labels == {
        first: EntityRecord("enemy", {
            "definition": known("MONSTER.A"), "block": known(4), "max_hp": known(20), "powers": {"state": "known"},
        }),
        second: EntityRecord("enemy", {
            "definition": known("MONSTER.A"), "hp": known(12), "block": known(2), "max_hp": known(20),
            "powers": {"state": "known"},
        }),
        removed: DifferenceSymbol.DELETE,
    }
    assert unproven not in result.labels
    assert len(result.changes) == 1
    assert isinstance(result.changes[0], CollectionChange)
    assert result.changes[0].collection == "enemies"
    assert transition_records(before, after).labels == {}

    covered = transition_records(
        before, after, proof, combat_coverage=CombatLabelCoverage(fields={second: frozenset({"hp"})}),
    )
    assert set(covered.labels) == {second, removed}
    target = covered.labels[second]
    assert isinstance(target, EntityRecord) and target.fields["block"] == known(0)


def test_history_uses_entity_edits_when_all_prior_enemies_are_accounted_for() -> None:
    before = _battle(_enemy("prior-0", known(6)), _enemy("prior-1", known(10)))
    after = _battle(_enemy("after-0", known(4)), _enemy("after-1", known(12)))
    proof = ArchiveContinuity(enemy_pairs=((1, 0),), removed_enemies=(0,))
    edits = transition_records(before, after, proof).changes
    assert [(edit.kind, edit.address.index) for edit in edits if isinstance(edit, EntityChange)] == [
        ("difference.remove", 0), ("difference.replace", 1), ("difference.add", 1),
    ]
    assert len(edits) == 3

    sparse = transition_records(before, after, ArchiveContinuity(enemy_pairs=((1, 0),)))
    assert len(sparse.changes) == 1 and isinstance(sparse.changes[0], CollectionChange)


def test_settled_history_retains_pairs_and_removals_through_forced_steps() -> None:
    action = CompleteAction("end_turn")
    alternate = CompleteAction("use", source="card")
    choice = ActionSpace([ActionRoot(action=action), ActionRoot(action=alternate)])
    forced = ActionSpace([ActionRoot(action=action)])
    snapshots = [
        DecisionSnapshot(
            DecisionRef("run", index), f"native-{index}", "catalog", "publication",
            _observation(enemies=enemies, hand=[_card("card", known(1))]),
            forced if index == 1 else choice, card_ref_scope="combat_decision_v1",
        ) for index, enemies in enumerate((
            [_enemy("a", known(6)), _enemy("b", known(10)), _enemy("c", known(5))],
            [_enemy("b2", known(8)), _enemy("a2", known(5))],
            [_enemy("a3", known(3)), _enemy("new", known(12))],
        ))
    ]
    start, middle, after = snapshots
    proofs = (
        ArchiveContinuity(hand_pairs=((0, 0),), enemy_pairs=((0, 1), (1, 0)), removed_enemies=(2,)),
        ArchiveContinuity(hand_pairs=((0, 0),), enemy_pairs=((1, 0),), removed_enemies=(0,)),
    )
    ledger = PolicyHistory(start)
    for previous, later, proof in zip((start, middle), (middle, after), proofs, strict=True):
        substantive = previous is start
        ledger.apply(SessionResult(
            ActionSubmission(previous.ref, f"request-{previous.ref.revision}", action), SessionStatus.ADVANCED,
            previous_native_revision=previous.native_revision, next=later, substantive=substantive,
            automatic=not substantive, evidence=ExecutionEvidence(NativeProgress(), continuity=proof),
        ))
    entry, = ledger.settled
    before_scene = SceneRecords.from_observation(entry.observation)
    after_scene = SceneRecords.from_observation(entry.next_observation)
    step = PolicyTrainingStep.from_transition(before_scene, after_scene, entry.action_space, entry.action, entry.continuity)
    changes = [token.components[0].record.kind for token in step.history_tokens[len(step.action_tokens):]]
    assert changes == ["difference.replace", "difference.remove", "difference.remove", "difference.add"]
    assert step.targets[EntityAddress("enemies", 0)].components[0].record.fields["hp"] == known(3)
    for position in (1, 2):
        assert step.targets[EntityAddress("enemies", position)].components[0].record.fields["symbol"] == "DELETE"


@pytest.mark.parametrize("zone", ["hand", "play"])
def test_card_cost_uses_the_shared_entity_target_at_the_prior_row(zone: str) -> None:
    old = _card("old", known(1))
    replacement = _card("new", known(0), can_play=False)
    before = SceneRecords.from_observation(_observation(**{zone: [old]}))
    after = SceneRecords.from_observation(_observation(**{zone: [_card("unpaired", known(2)), replacement]}))
    proof = ArchiveContinuity(hand_pairs=((0, 1),)) if zone == "hand" else ArchiveContinuity(play_pairs=((0, 1),))
    action = CompleteAction("end_turn")
    space = ActionSpace([ActionRoot(action=action)])
    settled = prepare_settled_history(before, after, space, action, proof)
    step = PolicyTrainingStep.from_transition(before, after, space, action, proof, settled=settled)
    assert step.history_tokens == settled.history
    assert [token.components[0].record.kind for token in settled.history[len(settled.action):]] == [
        "difference.replace", "difference.add",
    ]
    location = settled.history[-1].components[0].record
    assert location.fields == ({"collection": "play", "position": 0} if zone == "play" else {"collection": "hand"})
    assert step.targets.keys() == {EntityAddress(zone, 0)}
    target = step.targets[EntityAddress(zone, 0)].components[0].record
    assert target == EntityRecord("card", {
        "zone": zone, "description": {
            "definition": known("CARD.A"), "cost": {"kind": known("fixed"), "amount": known(0)},
            "can_play": known(True),
        },
    })
    assert not PolicyTrainingStep.from_transition(before, after, space, action).targets
    unknown_card = _card("new", {"state": "unknown"}, cost_kind="x")
    unknown = SceneRecords.from_observation(_observation(**{zone: [_card("unpaired", known(1)), unknown_card]}))
    assert not PolicyTrainingStep.from_transition(before, unknown, space, action, proof).targets
