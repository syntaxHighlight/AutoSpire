import asyncio
from hashlib import sha256
from os import getenv
from pathlib import Path
from struct import pack

import pytest
from protobuf import Oneof
from protobuf.wkt import Struct

from autospire import public_decision_pb as wire
from autospire.engine.session import EngineOptions, EngineSession
from autospire.publication import Publication
from autospire.rollouts.native_archive import (
    NativeArchiveAction,
    NativePublicArchiveError,
    iter_native_archive_packets,
    iter_native_public_archive,
)
from autospire.typed_publication import TypedActionAdvance, TypedAdvance, TypedDecision

_Family = wire.InstalledSceneEntityColumns.Family


def _packet(payload: bytes) -> bytes:
    size = len(payload)
    prefix = bytearray()
    while size >= 128:
        prefix.append((size & 127) | 128)
        size >>= 7
    prefix.append(size)
    return bytes(prefix) + payload


def _asset(family: _Family, data: bytes) -> wire.InstalledSceneEntityColumns:
    return wire.InstalledSceneEntityColumns(columns_id=sha256(bytes([family]) + data).digest(), family=family, data=data)


def _player_numbers(hp: int) -> wire.InstalledSceneEntityColumns:
    return _asset(_Family.PLAYER_NUMBERS, wire.PlayerNumberColumns(
        values=pack("<5i", hp, 77, 0, 0, 0), known=3, nulls=8,
    ).to_binary())


def _decision(revision: str, directory: wire.SceneEntityColumns) -> wire.PublicDecision:
    return wire.PublicDecision(
        decision="map_select", description="精确公开 – zero and null", context=wire.PublicContext(),
        player=wire.PublicPlayer(),
        autospire=wire.PublicScene(
            schema=Publication.schema, action_ir_schema=Publication.action_ir_schema,
            revision=revision, character="CHARACTER.IRONCLAD", card_parameter_format="columns_v1",
            entity_columns=directory,
        ),
    )


def test_cold_reader_preserves_order_exact_facts_and_asset_references(tmp_path: Path) -> None:
    initial_hp, later_hp = _player_numbers(0), _player_numbers(67)
    combat_numbers = _asset(_Family.COMBAT_NUMBERS, wire.CombatNumberColumns(values=bytes(32)).to_binary())
    scene_numbers = _asset(_Family.SCENE_NUMBERS, wire.SceneNumberColumns(values=pack("<4i", 1, 0, 0, 0), known=5).to_binary())
    initial_directory = wire.SceneEntityColumns(
        null_fields=[1, 2, 3, 4, 5], player_numbers=initial_hp.columns_id,
        combat_numbers=combat_numbers.columns_id, scene_numbers=scene_numbers.columns_id,
    )
    later_directory = wire.SceneEntityColumns(
        null_fields=[1, 2, 3, 4, 5], player_numbers=later_hp.columns_id,
        combat_numbers=combat_numbers.columns_id, scene_numbers=scene_numbers.columns_id,
    )
    initial = _decision("opening", initial_directory)
    initial.run_start = wire.RunStart(seed="EXACT-ARCHIVE", character="CHARACTER.IRONCLAD", ascension=0)
    command = wire.PublicCommand(action="select_map_node", args=wire.MoveArguments(col=1, row=0))
    progress = wire.ExecutionProgress(change=Oneof(field="zero", value=wire.EmptyFact()))
    fused = wire.ActionAdvance(
        action_after=_decision("sampled", later_directory),
        outcome=Oneof(field="advance", value=wire.PublicAdvance(
            version=2, start_revision="sampled", stop="limit", steps=[wire.DecisionStep(
                command=command, after=_decision("automatic-0", later_directory), completed=True, execution_progress=progress,
            )],
        )),
    )
    terminal = _decision("terminal", later_directory)
    terminal.decision, terminal.victory, terminal.outcome_source = "game_over", False, "player_death_completed"
    advance = wire.PublicAdvance(
        version=2, start_revision="automatic-0", stop="terminal", steps=[wire.DecisionStep(
            command=command, after=terminal, completed=True, execution_progress=progress,
        )],
    )
    replies = (
        wire.PublicReply(body=Oneof(field="decision", value=initial), public_column_epoch=3,
                         scene_entity_columns=[initial_hp, combat_numbers, scene_numbers]),
        wire.PublicReply(body=Oneof(field="action_advance", value=fused), public_column_epoch=3,
                         scene_entity_columns=[later_hp]),
        wire.PublicReply(body=Oneof(field="advance", value=advance), public_column_epoch=3),
    )
    prefix = b"".join(_packet(reply.to_binary()) for reply in replies)
    path = tmp_path / "episode.public.pb"
    path.write_bytes(prefix + b"\x80")  # An interrupted write began the next frame.

    opening, sampled, ending = iter_native_public_archive(
        path, byte_count=len(prefix), frame_count=3, prefix_sha256=sha256(prefix).hexdigest(),
    )
    assert isinstance(opening, TypedDecision)
    assert isinstance(sampled, TypedActionAdvance) and isinstance(sampled.advance, TypedAdvance)
    assert isinstance(ending, TypedAdvance)
    assert opening.extensions["revision"] == "opening"
    assert opening.fields["description"] == "精确公开 – zero and null"
    assert opening.fields["run_start"] == {"seed": "EXACT-ARCHIVE", "character": "CHARACTER.IRONCLAD", "ascension": 0}
    assert opening.diagnostic()["player"] == {"hp": 0, "max_hp": 77, "gold": None}
    assert sampled.after.diagnostic()["player"] == {"hp": 67, "max_hp": 77, "gold": None}
    assert sampled.after.extensions["revision"] == "sampled"
    assert sampled.advance.start_revision == "sampled"
    automatic = sampled.advance.steps[0]
    assert automatic.after.extensions["revision"] == ending.start_revision == "automatic-0"
    assert automatic.command == {"cmd": "action", "action": "select_map_node", "args": {"col": 1, "row": 0}}
    assert automatic.evidence["execution_progress"] == 0
    assert ending.steps[0].after.extensions["revision"] == "terminal"
    assert ending.steps[0].after.fields["victory"] is False
    assert opening.retained_public_columns[0] is not sampled.after.retained_public_columns[0]
    assert opening.retained_public_columns[1] is sampled.after.retained_public_columns[1]
    assert sampled.after.retained_public_columns[0] is ending.steps[0].after.retained_public_columns[0]


@pytest.mark.parametrize(("data", "size", "count", "message"), [
    (b"\x80", 1, 1, "truncated frame length"),
    (b"\x80\x80\x80\x80\x10", 5, 1, "invalid frame length"),
    (b"\x81\x80\x80\x20", 4, 1, "64 MiB"),
    (b"\x02a", 3, 1, "truncated frame body"),
    (b"\x02ab", 2, 1, "crosses the confirmed prefix"),
    (b"\x00", 1, 1, "empty frame"),
    (b"\x01a", 2, 0, "byte count"),
])
def test_cold_reader_rejects_malformed_prefix(tmp_path: Path, data: bytes, size: int, count: int, message: str) -> None:
    path = tmp_path / "episode.public.pb"
    path.write_bytes(data)
    with pytest.raises(NativePublicArchiveError, match=message):
        tuple(iter_native_public_archive(path, byte_count=size, frame_count=count, prefix_sha256=sha256(data).hexdigest()))


def test_cold_reader_checks_digest_and_rejects_control_packets(tmp_path: Path) -> None:
    path = tmp_path / "episode.public.pb"
    path.write_bytes(b"")
    with pytest.raises(NativePublicArchiveError, match="SHA-256"):
        tuple(iter_native_public_archive(path, byte_count=0, frame_count=0, prefix_sha256="0" * 64))

    data = _packet(wire.PublicReply(body=Oneof(field="control", value=Struct())).to_binary())
    path.write_bytes(data)
    with pytest.raises(NativePublicArchiveError, match="control reply"):
        tuple(iter_native_public_archive(path, byte_count=len(data), frame_count=1, prefix_sha256=sha256(data).hexdigest()))


def test_cold_reader_rejects_recipe_only_packets(tmp_path: Path) -> None:
    path = tmp_path / "episode.public.pb"
    message = wire.RecipeReply(kind=wire.RecipeReply.Kind.ADVANCE, start_revision="current", stop="pending")
    data = _packet(wire.PublicReply(body=Oneof(field="recipe", value=message)).to_binary())
    path.write_bytes(data)
    with pytest.raises(NativePublicArchiveError, match="exact public replies"):
        tuple(iter_native_public_archive(path, byte_count=len(data), frame_count=1, prefix_sha256=sha256(data).hexdigest()))


def test_archive_binds_empty_selection_and_automatic_progress_to_exact_execution(tmp_path: Path) -> None:
    player = _player_numbers(25)
    combat = _asset(_Family.COMBAT_NUMBERS, wire.CombatNumberColumns(values=bytes(32)).to_binary())
    scene = _asset(_Family.SCENE_NUMBERS, wire.SceneNumberColumns(values=bytes(16)).to_binary())
    directory = wire.SceneEntityColumns(null_fields=[1, 2, 3, 4, 5], player_numbers=player.columns_id,
                                        combat_numbers=combat.columns_id, scene_numbers=scene.columns_id)
    opening = _decision("opening", directory)
    # A loaded save publishes a run start without an act pool.
    opening.run_start = wire.RunStart(
        seed="exact-action-witness", character="CHARACTER.IRONCLAD", ascension=0,
        rng_mode="exact", rng_implementation="native_v1",
    )

    def successor(revision: str, completed: bool | None = None) -> wire.RecipeSuccessor:
        return wire.RecipeSuccessor(recipes=wire.DecisionRecipes(
            revision=revision, vocabulary_id="fixture", entities=wire.RecipeRows(offsets_u32=bytes(4)),
            routes=wire.RecipeRouteDomain(),
        ), completed=completed)

    initial = successor("opening")
    initial.run_start = opening.run_start
    first = wire.PublicReply(body=Oneof(field="decision", value=opening), public_column_epoch=3,
                             scene_entity_columns=[player, combat, scene], archive_recipe=wire.RecipeReply(successors=[initial]))
    progress = wire.ExecutionProgress(change=Oneof(field="zero", value=wire.EmptyFact()))
    direct, forced = successor("sampled"), successor("automatic", completed=True)
    forced.execution_progress = progress
    advance = wire.PublicAdvance(version=2, start_revision="sampled", stop="external", steps=[wire.DecisionStep(
        command=wire.PublicCommand(action="leave_rewards", args=wire.MoveArguments()),
        after=_decision("automatic", directory), completed=True, execution_progress=progress,
    )])
    fused = wire.PublicReply(body=Oneof(field="action_advance", value=wire.ActionAdvance(
        action_after=_decision("sampled", directory), outcome=Oneof(field="advance", value=advance),
    )), public_column_epoch=3, archive_recipe=wire.RecipeReply(
        kind=wire.RecipeReply.Kind.ACTION_ADVANCE, start_revision="sampled", stop="external", successors=[direct, forced],
    ), archive_actions=[
        wire.RecipeArchiveAction(revision="opening", command_ordinal=3, selection=wire.RecipeArchiveSelection()),
        wire.RecipeArchiveAction(revision="sampled", command_ordinal=0),
    ])
    path = tmp_path / "witness.public.pb"

    def read() -> tuple[tuple[NativeArchiveAction, ...], ...]:
        payload = _packet(first.to_binary()) + _packet(fused.to_binary())
        path.write_bytes(payload)
        return tuple(actions for _, _, actions in iter_native_archive_packets(
            path, byte_count=len(payload), frame_count=2, prefix_sha256=sha256(payload).hexdigest(),
        ))

    assert read() == ((), (NativeArchiveAction("opening", 3, ()), NativeArchiveAction("sampled", 0, None)))
    forced.execution_progress = None
    with pytest.raises(NativePublicArchiveError, match="exact execution evidence"):
        read()
    forced.execution_progress = progress
    removed = fused.archive_actions.pop()
    with pytest.raises(NativePublicArchiveError, match="lacks a recipe action witness"):
        read()
    fused.archive_actions.append(removed)
    opening.run_start = initial.run_start = None
    with pytest.raises(NativePublicArchiveError, match="lacks its opening run receipt"):
        read()


@pytest.mark.native_engine
@pytest.mark.skipif(getenv("AUTOSPIRE_NATIVE_TESTS") != "1", reason="requires the local C# game runtime")
def test_native_archive_matches_ipc_bytes_and_isolates_reused_runs(tmp_path: Path) -> None:
    async def check() -> None:
        options = EngineOptions(Path("vendor/sts2-cli"), Path(".local/runtime/dotnet/dotnet"))
        source = tmp_path / "first.public.pb"
        reused_source = tmp_path / "second.public.pb"
        async with await EngineSession.launch(options) as session:
            opening = await session.send_reply({
                **options.start_command("ADVANCE-PROBE"), "native_public_archive": str(source),
            })
            assert isinstance(opening.body, TypedDecision)
            revision = opening.body.extensions["revision"]
            before = source.stat().st_size
            repeated = await session.send_reply({"cmd": "get_state"})
            assert isinstance(repeated.body, TypedDecision) and repeated.body.extensions["revision"] == revision
            assert source.stat().st_size == before
            idle = await session.send_reply({"cmd": "advance", "revision": revision, "max_steps": 1})
            assert isinstance(idle.body, TypedAdvance) and not idle.body.steps
            action = await session.send_reply({
                "cmd": "action", "action": "choose_option", "args": {"option_index": 0},
                "advance": {"revision": revision, "max_steps": 1},
            })
            assert isinstance(action.body, (TypedDecision, TypedActionAdvance)), action.frame
            confirmed = await session.seal_public_archive()
            warm = await session.send_reply({
                **options.start_command("SECOND-PUBLIC-ARCHIVE", reuse=True), "native_public_archive": str(reused_source),
            })
            assert isinstance(warm.body, TypedDecision), warm.frame
            warm_confirmed = await session.seal_public_archive()

        for path, meta, expected in (
            (source, confirmed, (opening, idle, action)), (reused_source, warm_confirmed, (warm,)),
        ):
            frames = b"".join(_packet(reply.payload) for reply in expected)
            digest = sha256(frames).hexdigest()
            assert path.read_bytes() == frames
            assert meta["byte_count"] == len(frames) and meta["frame_count"] == len(expected)
            assert meta["prefix_sha256"] == digest
            cold = iter_native_public_archive(path, byte_count=len(frames), frame_count=len(expected), prefix_sha256=digest)
            assert [reply.diagnostic() for reply in cold] == [reply.frame for reply in expected]

        async with await EngineSession.launch(options) as session:
            rejected = await session.send_reply({
                **options.start_command("ALREADY-EXISTS"), "native_public_archive": str(source),
            })
            assert rejected.trace.response_type == "error", rejected.frame
            assert source.read_bytes() == b"".join(_packet(reply.payload) for reply in (opening, idle, action))

    asyncio.run(check())
