from base64 import b64encode
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from struct import pack

import numpy as np
import pytest
from protobuf import Oneof

from autospire import public_decision_pb as wire
from autospire.critic_inputs import (
    CriticDrawOrder,
    CriticEnemyMoves,
    CriticInputs,
    CriticUnknownRooms,
)
from autospire.engine import LINUX_X86_64_GAME_SHA256, ORIGINAL_GAME_SHA256
from autospire.identity import canonical_json, content_id, digest_bytes
from autospire.json_types import JSONObject, JSONValue, json_object, load_json
from autospire.publication import Publication
from autospire.rollouts.critic_replay import read_critic_replay, write_critic_replay
from autospire.rollouts.recipe_replay import RecipeArchive
from autospire.rollouts.trajectory import OBSERVATION_WIRE
from autospire.training.critic_credit import CriticCreditStep

_MOVE_ID = "a" * 64
_RUNS = ("run-one", "run-two")


def _packet(message: wire.PublicReply) -> bytes:
    payload = message.to_binary()
    size = len(payload)
    header = bytearray()
    while size >= 128:
        header.append(size & 127 | 128)
        size >>= 7
    header.append(size)
    return bytes(header) + payload


@pytest.fixture
def archive(tmp_path: Path) -> str:
    return _write_archive(tmp_path, catalog_id="catalog", policy_id="policy")


def _write_archive(
    tmp_path: Path, *, catalog_id: str, policy_id: str, game_sha256: str = ORIGINAL_GAME_SHA256,
) -> str:
    vocabulary = wire.RecipeVocabulary(vocabulary_id="VOCAB", definitions=["CARD", "ENCOUNTER"]).to_binary()
    (tmp_path / "recipe-vocabulary.pb").write_bytes(vocabulary)
    native = wire.RunStart(
        character="CHARACTER.IRONCLAD", ascension=0, seed="REPLAY", act_pool="standard_unlocked",
        rng_mode="exact", rng_implementation="native_v1",
    )
    start: JSONObject = {
        "engine": "engine", "game": game_sha256, "locale": "en", "seed": native.seed,
        "character": native.character, "ascension": native.ascension, "act_pool": native.act_pool,
        "rng_mode": native.rng_mode, "rng_implementation": native.rng_implementation,
    }
    start_id = content_id("cli_start", start)
    publication_id = digest_bytes(canonical_json([
        "engine", game_sha256, OBSERVATION_WIRE, "en", native.act_pool, catalog_id, None,
    ]))
    frames: list[bytes] = []
    actions: list[JSONValue] = []
    family = wire.InstalledSceneEntityColumns.Family
    columns = [
        wire.InstalledSceneEntityColumns(columns_id=sha256(bytes([kind]) + data).digest(), family=kind, data=data)
        for kind, data in (
            (family.PLAYER_NUMBERS, wire.PlayerNumberColumns(values=bytes(20)).to_binary()),
            (family.COMBAT_NUMBERS, wire.CombatNumberColumns(values=bytes(32)).to_binary()),
            (family.SCENE_NUMBERS, wire.SceneNumberColumns(values=bytes(16)).to_binary()),
        )
    ]
    directory = wire.SceneEntityColumns(
        null_fields=[1, 2, 3, 4, 5], player_numbers=columns[0].columns_id,
        combat_numbers=columns[1].columns_id, scene_numbers=columns[2].columns_id,
    )
    previous: str | None = None
    for index, (revision, count) in enumerate((("first", 2), ("forced", 1), ("second", 2), ("end", 0))):
        source = "run_ended_defeat" if not count else None
        progress: wire.ExecutionProgress | None = None
        if index == 2:
            progress = wire.ExecutionProgress(change=Oneof(
                field="delta", value=wire.ProgressByAct(floors_by_act=[1, 0, 0], bosses_by_act=[0, 0, 0]),
            ))
        elif index:
            progress = wire.ExecutionProgress(change=Oneof(field="zero", value=wire.EmptyFact()))
        decision = wire.PublicDecision(
            decision="map_select" if count else "game_over",
            autospire=wire.PublicScene(
                schema=Publication.schema, action_ir_schema=Publication.action_ir_schema, revision=revision,
                character="CHARACTER.IRONCLAD", card_parameter_format="columns_v1", entity_columns=directory,
            ),
            run_start=native if index == 0 else None, execution_progress=progress,
            victory=False if source else None, outcome_source=source,
        )
        successor = wire.RecipeSuccessor(
            recipes=wire.DecisionRecipes(
                revision=revision, vocabulary_id="VOCAB",
                entities=wire.RecipeRows(row_count=4, offsets_u32=pack("<5I", 0, 1, 2, 3, 4), indices_u32=bytes(16)),
                sections=[wire.RecipeSection(collection=name, count=1)
                          for name in ("context", "combat", "enemies", "map_nodes")],
                routes=wire.RecipeRouteDomain(actions=[
                    wire.RecipeActionRoute(operation="choose", command_ordinal=0),
                    wire.RecipeActionRoute(operation="travel", command_ordinal=1, operands=[
                        wire.RecipeActionOperand(role=role, value=Oneof(field=kind, value=value))
                        for role, kind, value in (("map_node", "row", 3), ("row", "scalar", 1), ("col", "scalar", 0))
                    ]),
                ][:count]),
            ),
            run_start=decision.run_start, execution_progress=progress, victory=False if source else None,
            outcome_source=source,
        )
        witnesses: list[wire.RecipeArchiveAction] = []
        if previous is not None:
            ordinal = int(previous != "forced")
            witnesses.append(wire.RecipeArchiveAction(revision=previous, command_ordinal=ordinal))
            actions.append({"before": previous, "after": revision, "sequence": index, "route": ordinal,
                            "behavior_logp": -0.3 if ordinal else None, "choice_domains": []})
        frames.append(_packet(wire.PublicReply(
            body=Oneof(field="decision", value=decision), archive_recipe=wire.RecipeReply(successors=[successor]),
            archive_actions=witnesses, public_column_epoch=1, scene_entity_columns=columns if index == 0 else None,
        )))
        previous = revision
    public_archive = b"".join(frames)
    public_digest = digest_bytes(public_archive)
    rows: list[JSONValue] = []
    for index, run_id in enumerate(_RUNS, 1):
        base = f"lane-{index}-run-1.public"
        (tmp_path / (base + ".pb")).write_bytes(public_archive)
        behavior = canonical_json({
            "type": "recipe_behavior", "run_id": run_id, "policy_id": policy_id, "catalog_id": catalog_id,
            "start_id": start_id, "publication_id": publication_id, "native_archive_sha256": public_digest,
            "vocabulary_id": "VOCAB", "initial_revision": "first", "actions": actions,
        })
        (tmp_path / (base + ".actions.json")).write_bytes(behavior)
        rows.append({
            "run_id": run_id, "stop": "terminal", "lane": index, "episode": 1, "start": start,
            "start_id": start_id, "publication_id": publication_id,
            "last_verified_native_step": {"revision": 3, "native_revision": "end"},
            "native_archive": {
                "file": base + ".pb", "actions": base + ".actions.json", "actions_sha256": digest_bytes(behavior),
                "prefix_sha256": public_digest, "byte_count": len(public_archive), "frame_count": len(frames),
            },
        })
    manifest = canonical_json({
        "type": "recipe_collection_summary", "vocabulary_id": "VOCAB",
        "recipe_vocabulary": {"file": "recipe-vocabulary.pb", "sha256": digest_bytes(vocabulary)},
        "catalog": {"id": catalog_id}, "model": {"policy_id": policy_id},
        "rng_mode": native.rng_mode, "rng_implementation": native.rng_implementation, "lanes": [{"episodes": rows}],
    })
    (tmp_path / "summary.json").write_bytes(manifest)
    return digest_bytes(manifest)


@pytest.mark.metal
@pytest.mark.parametrize("mismatch", [None, "catalog", "policy"])
def test_fixed_replay_validates_identity_before_preparing_settled_steps_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mismatch: str | None,
) -> None:
    from mlx.utils import tree_flatten

    from autospire.config import CriticConfig, ModelConfig, TrainingConfig, read_config
    from autospire.mlx_model.recipe_policy import RecipePolicy
    from autospire.mlx_model.recipe_runtime import recipe_policy
    from autospire.mlx_model.recipe_steps import PreparedRecipeDecision, RecipeStep
    from autospire.mlx_model.scene_layout import SceneEncoding, SceneLayout
    from autospire.recipes import DecisionRecipes
    from autospire.training._support import _training_optimizer_state
    from autospire.training.checkpoint import save_checkpoint
    from autospire.training.optimizing import make_optimizer
    from autospire.training import replay as training

    fields = read_config(Path(__file__).with_name("fixtures") / "rloo.json")
    fields["mlxCacheLimitMiB"] = None
    configuration = TrainingConfig.from_json(fields)
    model_config = ModelConfig(16, 2, 2, 1, "A | A", critic=CriticConfig(layers=0, readout_hidden_width=24))
    model = recipe_policy(4096 + 3 + 2, model_config, critic_move_count=2)
    optimizer = make_optimizer(model, configuration.optimizer_configuration())
    catalog_id = "b" * 64
    checkpoint = save_checkpoint(
        tmp_path / "checkpoints", 0, experiment_id=configuration.experiment_id(model_config),
        model_configuration=model_config.to_json(), catalog_id=catalog_id,
        vocabulary={
            "definitionCatalogID": catalog_id, "recipeVocabularyID": "VOCAB",
            "criticMoveVocabularyID": _MOVE_ID, "criticMoveCount": 2,
        },
        optimizer_configuration=configuration.optimizer_configuration(),
        weights=dict(tree_flatten(model.parameters())), optimizer_state=_training_optimizer_state(model, optimizer),
    )
    public = tmp_path / "recording" / "public"
    public.mkdir(parents=True)
    digest = _write_archive(
        public,
        catalog_id="wrong-catalog" if mismatch == "catalog" else catalog_id,
        policy_id="wrong-policy" if mismatch == "policy" else checkpoint.policy_id,
    )
    private_digest = _sidecar(public.parent / "critic-inputs.json", [
        wire.CriticInputs(revision="first"), wire.CriticInputs(revision="second"),
    ])
    (public.parent / "recording.json").write_bytes(canonical_json({
        "type": "rloo_recording", "checkpoint_id": training._recording_checkpoint_id(checkpoint),
        "training_configuration": {**fields, "trainingSeed": str(fields["trainingSeed"])},
        "public_manifest_sha256": digest, "critic_sha256": private_digest, "run_ids": list(_RUNS),
    }))

    reports: list[JSONValue] = []
    if mismatch is not None:
        monkeypatch.setattr(training, "recipe_policy", lambda *args, **kwargs: pytest.fail("prepared a mismatched archive"))
        error = "checkpoint's native catalog" if mismatch == "catalog" else "selected frozen policy"
        with pytest.raises(ValueError, match=error):
            training.replay_rloo(checkpoint.directory, public.parent, emit=reports.append)
        return

    constructed: list[RecipeStep] = []
    prepared: list[PreparedRecipeDecision] = []
    post_init = RecipeStep.__post_init__
    prepare_decision = RecipePolicy.prepare_decision

    def observe(step: RecipeStep) -> None:
        post_init(step)
        constructed.append(step)

    def observe_preparation(
        policy: RecipePolicy, decision: DecisionRecipes, *,
        layout: SceneLayout | None = None, encoding: SceneEncoding | None = None,
    ) -> PreparedRecipeDecision:
        item = prepare_decision(policy, decision, layout=layout, encoding=encoding)
        prepared.append(item)
        return item

    monkeypatch.setattr(RecipeStep, "__post_init__", observe)
    monkeypatch.setattr(RecipePolicy, "prepare_decision", observe_preparation)
    training.replay_rloo(checkpoint.directory, public.parent, emit=reports.append)
    profile, update = reports
    assert isinstance(profile, dict) and profile["type"] == "rloo_profile_input"
    assert profile["episode_steps"] == [2, 2]
    assert isinstance(update, dict) and update["type"] == "rloo_update_profile"
    assert json_object(update["metrics"], "update metrics")["didUpdate"] is True
    assert [step.decision.revision for step in constructed] == ["first", "second", "first", "second"]
    for step, item in zip(constructed, prepared, strict=True):
        assert step.prepared is item and item.decision is step.decision
        assert item.scene is step.scene and item.encoding is step.encoding


def test_recipe_archive_checks_the_original_game_digest(tmp_path: Path) -> None:
    linux = tmp_path / "linux"
    linux.mkdir()
    digest = _write_archive(linux, catalog_id="catalog", policy_id="policy", game_sha256=LINUX_X86_64_GAME_SHA256)
    assert RecipeArchive.open(linux, digest).read_prefix(_RUNS[0]).stop == "terminal"

    unknown = tmp_path / "unknown"
    unknown.mkdir()
    digest = _write_archive(unknown, catalog_id="catalog", policy_id="policy", game_sha256="e" * 64)
    with pytest.raises(ValueError, match="disagrees with its archive identity"):
        RecipeArchive.open(unknown, digest).read_prefix(_RUNS[0])


def test_reopened_recipe_archive_authenticates_behavior_and_native_witness(tmp_path: Path, archive: str) -> None:
    reader = RecipeArchive.open(tmp_path, archive)
    evidence_file = tmp_path / "lane-1-run-1.public.actions.json"
    evidence = json_object(load_json(evidence_file.read_bytes()), "recipe behavior")
    actions = evidence["actions"]
    assert isinstance(actions, list)
    json_object(actions[0], "action")["route"] = 0
    changed_evidence = canonical_json(evidence)
    evidence_file.write_bytes(changed_evidence)
    with pytest.raises(ValueError, match="digest mismatch"):
        reader.read_prefix(_RUNS[0])

    manifest_file = tmp_path / "summary.json"
    manifest = json_object(load_json(manifest_file.read_bytes()), "recipe manifest")
    lanes = manifest["lanes"]
    assert isinstance(lanes, list)
    episodes = json_object(lanes[0], "archive lane")["episodes"]
    assert isinstance(episodes, list)
    binding = json_object(json_object(episodes[0], "archive episode")["native_archive"], "archive binding")
    binding["actions_sha256"] = digest_bytes(changed_evidence)
    changed_manifest = canonical_json(manifest)
    manifest_file.write_bytes(changed_manifest)
    with pytest.raises(ValueError, match="action accepted by the native engine"):
        RecipeArchive.open(tmp_path, digest_bytes(changed_manifest)).read_prefix(_RUNS[0])


def test_private_critic_round_trip_matches_settled_steps_and_rebuilds_credit(tmp_path: Path, archive: str) -> None:
    reader = RecipeArchive.open(tmp_path, archive)
    public = reader.read_group(_RUNS)
    assert reader.vocabulary.message.vocabulary_id == "VOCAB"
    assert all(episode.critic_inputs is None and episode.critic_credit is None for episode in public)
    assert [step.decision.revision for step in public[0].steps] == ["first", "second"]
    inputs = (
        CriticInputs("first", CriticDrawOrder(np.array([4097], dtype=">u4"), np.array([0], dtype=">u4")),
                     np.array([4098, 4098], dtype=">u4"), None,
                     CriticEnemyMoves(np.array([0], dtype="<u4"), np.array([1], dtype="<u4")),
                     CriticUnknownRooms(np.array([0], dtype="<u4"), np.array([3], dtype="u1"))),
        CriticInputs("second", CriticDrawOrder(np.array([], dtype="<u4"), np.array([], dtype="<u4")),
                     None, np.array([4098], dtype="<u4"), None, None),
    )
    private = tmp_path / "critic.replay"
    episodes = tuple(replace(episode, critic_inputs=inputs, critic_move_vocabulary_id=_MOVE_ID, critic_move_count=2)
                     for episode in public)
    digest = write_critic_replay(private, episodes, move_vocabulary_id=_MOVE_ID, move_count=2)
    assert private.stat().st_mode & 0o777 == 0o600
    with pytest.raises(FileExistsError):
        write_critic_replay(private, episodes, move_vocabulary_id=_MOVE_ID, move_count=2)
    replay = read_critic_replay(private, digest, move_vocabulary_id=_MOVE_ID, move_count=2)
    restored = reader.read_group(_RUNS[::-1], critic=replay)
    assert [episode.run_id for episode in restored] == list(_RUNS[::-1])
    for episode in restored:
        assert episode.behavior_logps == (-0.3, -0.3)
        assert episode.critic_move_vocabulary_id == _MOVE_ID and episode.critic_move_count == 2
        assert episode.critic_credit == (
            CriticCreditStep(0.0, True, 1),
            CriticCreditStep(1 / 191, True, 1, battle_survived=False),
        )
        assert episode.critic_inputs is not None
        first, second = episode.critic_inputs
        assert first is not None and first.revision == "first" and first.normal_definition_indices is not None
        assert first.normal_definition_indices.tolist() == [4098, 4098]
        assert first.elite_definition_indices is None
        assert first.draw_order is not None and first.draw_order.card_definition_index.tolist() == [4097]
        assert first.enemy_moves is not None and first.enemy_moves.move_index.tolist() == [1]
        assert first.unknown_rooms is not None and first.unknown_rooms.room_kind.tolist() == [3]
        assert second is not None and second.revision == "second" and second.elite_definition_indices is not None
        assert second.elite_definition_indices.tolist() == [4098]
        assert second.draw_order is not None and second.draw_order.card_definition_index.size == 0
        assert second.enemy_moves is None and second.unknown_rooms is None


def _sidecar(path: Path, messages: list[wire.CriticInputs]) -> str:
    rows = [b64encode(message.to_binary()).decode("ascii") for message in messages]
    payload = canonical_json({
        "type": "critic_profile_inputs", "move_vocabulary_id": _MOVE_ID, "move_count": 2,
        "runs": [{"run_id": run_id, "inputs": list(rows)} for run_id in _RUNS],
    })
    path.write_bytes(payload)
    return digest_bytes(payload)


@pytest.mark.parametrize(("revisions", "error"), [
    (("second", "first"), "archived decision revision"),
    (("first",), "do not cover"),
    (("first", "second", "end"), "exceed"),
    (("first", "first"), "duplicate revision"),
])
def test_private_replay_rejects_misaligned_revisions(
    tmp_path: Path, archive: str, revisions: tuple[str, ...], error: str,
) -> None:
    private = tmp_path / "critic.replay"
    digest = _sidecar(private, [wire.CriticInputs(revision=revision) for revision in revisions])
    with pytest.raises(ValueError, match=error):
        replay = read_critic_replay(private, digest, move_vocabulary_id=_MOVE_ID, move_count=2)
        RecipeArchive.open(tmp_path, archive).read_group(_RUNS, critic=replay)


def test_private_replay_validates_digest_vocabulary_and_bound_rows(tmp_path: Path, archive: str) -> None:
    private = tmp_path / "critic.replay"
    digest = _sidecar(private, [
        wire.CriticInputs(revision="first", enemy_moves=wire.CriticEnemyMoves(
            enemy_row_u32=pack("<I", 1), move_index_u32=pack("<I", 0),
        )),
        wire.CriticInputs(revision="second"),
    ])
    with pytest.raises(ValueError, match="digest mismatch"):
        read_critic_replay(private, "0" * 64, move_vocabulary_id=_MOVE_ID, move_count=2)
    with pytest.raises(ValueError, match="vocabulary mismatch"):
        read_critic_replay(private, digest, move_vocabulary_id=_MOVE_ID, move_count=1)
    with pytest.raises(ValueError, match="vocabulary mismatch"):
        read_critic_replay(private, digest, move_vocabulary_id="b" * 64, move_count=2)
    replay = read_critic_replay(private, digest, move_vocabulary_id=_MOVE_ID, move_count=2)
    reader = RecipeArchive.open(tmp_path, archive)
    with pytest.raises(ValueError, match="exactly the selected archive runs"):
        reader.read_group((_RUNS[0], "absent"), critic=replay)
    with pytest.raises(ValueError, match="enemies rows"):
        reader.read_group(_RUNS, critic=replay)
