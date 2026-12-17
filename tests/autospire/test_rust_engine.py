"""Unit and integration tests for the in-process Rust STS2 v0.114.0 simulator adapter."""

from __future__ import annotations

import asyncio
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from textwrap import dedent

import pytest

from autospire.critic_inputs import _MAX_DRAW_ORDER, _MAX_ENCOUNTER_PREFIX
from autospire.engine import RunTarget
from autospire.engine.rust_session import (
    RustEngineSession,
    _library_filename,
    _load_rust_library,
    is_rust_sim_fork,
)
from autospire.engine.session import EngineOptions, EngineSession
from autospire.engine.training_vocabulary import InstalledVocabulary
from autospire.engine.transport import EngineError
from autospire.recipes import RecipeError, RecipeVocabulary
from autospire.representation.recipe_steps import RecipeStep, RecipeTargets, _observed_sections, forced_recipe_action

REPO_ROOT = Path(__file__).resolve().parents[2]
RUST_FORK = REPO_ROOT / "vendor" / "spire-sim"


def _rust_library_ready() -> bool:
    target = RUST_FORK / "target" / "campaign" / "release"
    return any((target / name).is_file() for name in ("libspire_native.dylib", "libspire_native.so"))


@pytest.fixture(scope="module")
def rust_vocab() -> RecipeVocabulary:
    if not _rust_library_ready():
        pytest.skip("compiled libspire_native not present")
    lib = _load_rust_library(str(RUST_FORK / "target" / "campaign" / "release" / _library_filename()))
    installed = InstalledVocabulary.load(lib, REPO_ROOT, RUST_FORK)
    return RecipeVocabulary(installed, installed.plan.table_size)


def test_is_rust_sim_fork_detection() -> None:
    assert is_rust_sim_fork(RUST_FORK) is True
    assert is_rust_sim_fork(REPO_ROOT / "vendor" / "sts2-cli") is False
    assert is_rust_sim_fork(REPO_ROOT / "nonexistent-dir") is False


def test_move_vocabulary_loaded_from_v0114_actors(rust_vocab: RecipeVocabulary) -> None:
    assert isinstance(rust_vocab.message, InstalledVocabulary)
    moves = rust_vocab.message.plan.moves
    assert "STUNNED" in moves
    assert "MOVE:CORPSE_SLUG.WHIP_SLAP_MOVE" in moves
    assert len(moves) >= 300


def test_rust_catalog_profiles_build_valid_vocabulary(rust_vocab: RecipeVocabulary) -> None:
    assert len(rust_vocab.message.definitions) > 500
    assert "CARD.STRIKE_IRONCLAD" in rust_vocab.message.definitions
    assert "ENCOUNTER.CORPSE_SLUGS_WEAK" in rust_vocab.message.definitions


@pytest.mark.skipif(not _rust_library_ready(), reason="compiled libspire_native not present")
def test_rust_session_lifecycle_all_characters_and_critic(rust_vocab: RecipeVocabulary) -> None:
    async def _run() -> None:
        opts = EngineOptions(fork=Path("vendor/spire-sim"), repository=REPO_ROOT)
        async with await EngineSession.launch(opts) as session:
            assert isinstance(session, RustEngineSession)
            await session.install_recipe_vocabulary(rust_vocab.message, critic_inputs=True)
            assert session.critic_move_count >= 300

            saw_automatic = False
            saw_travel = False
            saw_continuity = False
            saw_critic_draw = False
            saw_critic_moves = False
            saw_critic_encounters = False

            for char in ("Ironclad", "Silent", "Defect", "Regent", "Necrobinder", "Fool"):
                target = RunTarget(character=char, ascension=0)
                started = await session.start_recipe_run(f"rusttest-{char}", target=target)
                assert started.effective.character == f"CHARACTER.{char.upper()}"
                reply = started.body
                assert not isinstance(reply, dict)
                succ = reply.successors[0]
                ((decision, _),) = reply.bind_with_continuity(rust_vocab)
                assert decision.entities.row_count > 0
                assert decision.routes is not None and len(decision.routes.actions) > 0

                for _ in range(40):
                    assert decision.routes is not None
                    if succ.victory is not None:
                        break
                    for action in decision.routes.actions:
                        if action.operation == "travel":
                            roles = {(op.role, op.kind) for op in action.operands}
                            assert ("map_node", "row") in roles
                            assert ("row", "scalar") in roles
                            assert ("col", "scalar") in roles
                            saw_travel = True
                    critic = reply.bind_critic_inputs(
                        rust_vocab,
                        decision,
                        requested=True,
                        move_count=session.critic_move_count,
                    )
                    if critic is not None:
                        def_limit = 1 + len(rust_vocab.message.definitions)
                        if critic.draw_order is not None:
                            assert 0 < critic.draw_order.card_definition_index.size <= _MAX_DRAW_ORDER
                            assert int(critic.draw_order.card_definition_index.min()) >= 0
                            assert int(critic.draw_order.card_definition_index.max()) < def_limit
                            saw_critic_draw = True
                        if critic.enemy_moves is not None:
                            assert int(critic.enemy_moves.move_index.max()) < session.critic_move_count
                            saw_critic_moves = True
                        if critic.normal_definition_indices is not None:
                            assert critic.normal_definition_indices.size <= _MAX_ENCOUNTER_PREFIX
                            saw_critic_encounters = True
                        if critic.elite_definition_indices is not None:
                            assert critic.elite_definition_indices.size <= _MAX_ENCOUNTER_PREFIX
                            saw_critic_encounters = True
                    elif forced_recipe_action(decision) is None:
                        pytest.fail("Non-forced decision missing CriticInputs")

                    picks = None
                    if decision.routes.choice is not None:
                        prefix, _ = await session.publish_recipe_prefix(decision, 0, ())
                        while "submit" not in prefix.legal:
                            target_index = prefix.legal[0]
                            assert isinstance(target_index, int)
                            prefix, _ = await session.publish_recipe_prefix(decision, 0, prefix.selection, target_index)
                        picks = prefix.selection
                    step_reply = await session.send_recipe_action(decision.revision, 0, picks)
                    reply = step_reply.body
                    assert not isinstance(reply, dict)
                    assert len(reply.successors) == 1
                    succ = reply.successors[-1]
                    ((after, continuity),) = reply.bind_with_continuity(rust_vocab, decision)
                    assert after.native_observed == (decision.revision, _observed_sections(decision, after))
                    saw_automatic |= succ.native_forced_steps > 0
                    assert succ.native_steps >= 1 + succ.native_forced_steps
                    assert forced_recipe_action(after) is None
                    assert continuity is not None and continuity.from_revision == decision.revision
                    saw_continuity |= bool(continuity.pairs)
                    decision = after

            assert saw_automatic, "expected forced steps to settle inside Rust"
            assert saw_travel, "expected at least one map travel decision"
            assert saw_continuity, "expected non-empty entity continuity across steps"
            assert saw_critic_draw, "expected privileged draw_order critic inputs in combat"
            assert saw_critic_moves, "expected privileged enemy_moves critic inputs in combat"
            assert saw_critic_encounters, "expected privileged normal/elite encounter critic inputs"

    asyncio.run(_run())


@pytest.mark.skipif(not _rust_library_ready(), reason="compiled libspire_native not present")
def test_native_catalog_survives_restarting_the_event_loop() -> None:
    # A previous test loading the allocator on the main thread would hide a cold-start crash.
    script = dedent("""
        import asyncio
        from pathlib import Path
        from autospire.engine.session import EngineOptions, EnginePool

        async def load():
            opts = EngineOptions(fork=Path("vendor/spire-sim"), repository=Path.cwd())
            async with EnginePool(opts, 1) as pool, await pool.acquire() as lease:
                catalog = await lease.session.load_catalog()
                return catalog.plan.table_size

        first = asyncio.run(load())
        second = asyncio.run(load())
        assert first == second > 0
    """)
    subprocess.run([sys.executable, "-X", "faulthandler", "-c", script], cwd=REPO_ROOT, check=True)


def test_published_buffers_and_execution_authority(rust_vocab: RecipeVocabulary) -> None:
    async def exercise() -> None:
        opts = EngineOptions(fork=Path("vendor/spire-sim"), repository=REPO_ROOT)
        async with await RustEngineSession.launch(opts) as session:
            await session.install_recipe_vocabulary(rust_vocab.message)
            started = await session.start_recipe_run("batch009-1212-fixed", target=RunTarget(character="Ironclad", ascension=0))
            body = started.body
            assert not isinstance(body, dict)
            ((decision, _),) = body.bind_with_continuity(rust_vocab)
            retained = decision.entities.parts[0].indices[:]
            snapshot = retained.copy()
            assert not retained.flags.writeable
            with pytest.raises(ValueError):
                retained.setflags(write=True)
            with pytest.raises(EngineError, match="route"):
                await session.send_recipe_action(decision.revision, -1)
            for _ in range(6):
                revision = decision.revision
                body = (await session.send_recipe_action(revision, 0)).body
                with pytest.raises(EngineError, match="revision"):
                    await session.send_recipe_action(revision, 0)
                assert not isinstance(body, dict)
                ((decision, _),) = body.bind_with_continuity(rust_vocab)
            root, _ = await session.publish_recipe_prefix(decision, 0, ())
            assert 0 in root.legal and "submit" in root.legal
            with pytest.raises(EngineError, match="completion"):
                await session.send_recipe_action(decision.revision, 0, None)
            session.begin_trajectory()
            prefix, _ = await session.publish_recipe_prefix(decision, 0, (), 0)
            assert prefix.selection == (0,) and prefix.legal == ("submit",)
            with pytest.raises(EngineError, match="prefix"):
                await session.publish_recipe_prefix(decision, 0, (), 0)
            session.record_behavior(-0.125)
            reply = await session.send_recipe_action(decision.revision, 0, (0,))
            assert reply.trace.sequence == 7
            assert not isinstance(reply.body, dict)
            after, = reply.body.bind(rust_vocab, decision)
            step = RecipeStep(decision, 0, (0,), RecipeTargets((), after.entities, ()), after=after)
            assert after.native_observed is not None
            assert step.observed is after.native_observed[1]
            assert step.observed == _observed_sections(decision, after)
            trajectory = session.take_trajectory()
            assert trajectory.logps([step]) == (-0.125,)
            with pytest.raises(EngineError, match="different native boundary"):
                trajectory.logps([replace(step, after=step.decision)])
            with pytest.raises(EngineError, match="different native boundary"):
                trajectory.logps([replace(step, decision=replace(step.decision, revision="another-run"))])
            for changed in (None, (), (1,)):
                with pytest.raises(EngineError, match="executed native path"):
                    trajectory.logps([replace(step, selection=changed)])
            await session.start_recipe_run("another-episode", reuse=True)
            with pytest.raises(EngineError, match="revision"):
                await session.send_recipe_action(decision.revision, 0, (0,))
            del started
        assert (snapshot == retained).all()
        assert trajectory.logps([step]) == (-0.125,)

    asyncio.run(exercise())


@pytest.mark.parametrize("ending", ["success", "failure", "cancel", "cancel_failure"])
def test_native_action_waits_for_consumer_before_publishing_or_retiring(
    rust_vocab: RecipeVocabulary, monkeypatch: pytest.MonkeyPatch, ending: str,
) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event, get_ident

    async def exercise() -> None:
        options = EngineOptions(fork=RUST_FORK, repository=REPO_ROOT)
        loop = asyncio.get_running_loop()
        entered, release = asyncio.Event(), Event()
        calls = []
        async with await RustEngineSession.launch(options) as session:
            await session.install_recipe_vocabulary(rust_vocab.message)
            start = await session.start_recipe_run("batch009-1212-fixed", target=RunTarget("Ironclad", 0))
            assert not isinstance(start.body, dict)
            root, = start.body.bind(rust_vocab)
            session.begin_trajectory()
            session.record_behavior(-0.125)
            decode = session._decode_action

            def observe_decode(*args):
                calls.append(("decode", get_ident()))
                return decode(*args)

            def consume(reply):
                calls.append(("consume", get_ident()))
                loop.call_soon_threadsafe(entered.set)
                assert release.wait(5)
                if ending.endswith("failure"):
                    raise RecipeError("failed settlement")
                after, = reply.body.bind(rust_vocab, root)
                return after

            monkeypatch.setattr(session, "_decode_action", observe_decode)
            with ThreadPoolExecutor(max_workers=1) as executor:
                worker = executor.submit(get_ident).result()
                task = asyncio.create_task(session.consume_recipe_action(
                    root.revision, 0, None, consume, executor=executor,
                ))
                try:
                    await asyncio.wait_for(entered.wait(), 3)
                    assert calls == [("decode", worker), ("consume", worker)]
                    assert not session.can_reuse
                    with pytest.raises(EngineError, match="confirmed"):
                        session.take_trajectory()
                    if ending.startswith("cancel"):
                        for _ in range(2):
                            task.cancel()
                            await asyncio.sleep(0)
                            assert not task.done()
                        retiring = asyncio.create_task(session.retire())
                        await asyncio.sleep(0)
                        assert session.is_running and not retiring.done()
                finally:
                    release.set()
                if ending.startswith("cancel"):
                    with pytest.raises(asyncio.CancelledError):
                        await task
                    await retiring
                    assert not session.is_running
                elif ending == "failure":
                    with pytest.raises(RecipeError, match="failed settlement"):
                        await task
                    assert not session.can_reuse
                    with pytest.raises(EngineError, match="confirmed"):
                        session.take_trajectory()
                    with pytest.raises(EngineError, match="revision"):
                        await session.send_recipe_action(root.revision, 0)
                else:
                    after = await task
                    assert session.can_reuse
                    trajectory = session.take_trajectory()
                    assert trajectory.boundaries == [root, after]
                    step = RecipeStep(root, 0, None, RecipeTargets((), after.entities, ()), after=after)
                    assert trajectory.logps([step]) == (-0.125,)

    asyncio.run(exercise())


def test_unconfirmed_step_cannot_be_retried_or_delivered_to_a_peer(
    rust_vocab: RecipeVocabulary,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def exercise() -> None:
        options = EngineOptions(fork=RUST_FORK, repository=REPO_ROOT, command_timing=True)
        async with await RustEngineSession.launch(options) as a, await RustEngineSession.launch(options) as b:
            for session in (a, b):
                await session.install_recipe_vocabulary(rust_vocab.message)
            first, second = await asyncio.gather(a.start_recipe_run("lane-a"), b.start_recipe_run("lane-b"))
            assert not isinstance(first.body, dict) and not isinstance(second.body, dict)
            left = first.body.bind(rust_vocab)[0]
            right = second.body.bind(rust_vocab)[0]
            with pytest.raises(EngineError, match="revision"):
                await b.send_recipe_action(left.revision, 0)
            original = a._advance
            calls = []

            async def drop_reply(route: int) -> None:
                await original(route)
                calls.append(route)
                raise EngineError("lost reply")

            monkeypatch.setattr(a, "_advance", drop_reply)
            with pytest.raises(EngineError, match="lost reply"):
                await a.send_recipe_action(left.revision, 0)
            with pytest.raises(EngineError, match="revision"):
                await a.send_recipe_action(left.revision, 0)
            assert calls == [0] and not a.can_reuse
            reply = await b.send_recipe_action(right.revision, 0)
            assert reply.trace.sequence == 1 and reply.trace.response_bytes > 0
            assert reply.trace.native and "recipe_encode_ms" in reply.trace.native
            assert not isinstance(reply.body, dict)
            with pytest.raises(RecipeError, match="predecessor"):
                reply.body.bind(rust_vocab, left)
            assert reply.body.bind(rust_vocab, right)[0].revision != right.revision

    asyncio.run(exercise())


@pytest.mark.parametrize(("selection", "expected"), [(None, [2]), ((), [3]), ((1, 0), [1, 0, 0]), ((1,), [1, 1]), ((0,), [0, 0])])
def test_buffered_selection_consumes_only_the_published_path(
    rust_vocab: RecipeVocabulary,
    monkeypatch: pytest.MonkeyPatch,
    selection: tuple[int, ...] | None,
    expected: list[int],
) -> None:
    """Drive the native column reader with controlled replies, including a new Act and deck."""
    import ctypes as ct
    from unittest.mock import Mock

    import numpy as np

    from autospire.engine.native_frame import NativeFrame, View
    from autospire.engine.training_vocabulary import SECTIONS
    from autospire.representation.symbols import OPERATIONS, ROLES
    from autospire.rollouts.recipe_collection import _Ledger

    owners = []
    implicit = selection == (0,)
    required = 2 if selection == (1,) else int(implicit)
    sizes = []
    issued: list[int] = []

    def frame(act: int, cards: list[int], picked: list[int], verbs: list[str]) -> NativeFrame:
        v = View(act=act, floor=act)
        opts = [i for i in range(1, 3) if i not in picked]
        changed = [[0, 0, 0], [1, 1, 0], [2, 1, 1]] if act == 2 else []
        columns = [
            [0, 1, 2, 3, 4],
            [act, *cards, 4],
            [1.0, 1.0, 1.0, 1.0],
            [[SECTIONS.index("player"), 1], [SECTIONS.index("deck"), 2], [SECTIONS.index("map_nodes"), 1]],
            [],
            [OPERATIONS.index(op) for op in verbs],
            [[i, ROLES.index("source"), 0, opts[i]] for i, op in enumerate(verbs) if op == "select_one"],
            [],
            [required, 1 if implicit else 2, int("cancel" in verbs), 1, len(picked), *picked] if act == 1 else [],
            [],
            [],
            changed,
            changed,
        ]
        for i, values in enumerate(columns):
            arr = np.array(values, dtype=np.float32 if i == 2 else np.uint32)
            owners.append(arr)
            v.columns[i].data = arr.ctypes.data
            v.columns[i].size = arr.nbytes
        result = NativeFrame(Mock(spec=ct.CDLL), v, owners, 1.0)
        sizes.append(result.nbytes)
        return result

    async def advance(command: int | tuple[str, str, int], *, settle: bool = True) -> NativeFrame:
        if not isinstance(command, int):
            if implicit:
                return frame(1, [20, 21], [], ["select_one"])
            return frame(1, [20, 21], [], ["select_one", "select_one", "cancel", "finish_selection"])
        issued.append(command)
        if selection and len(issued) < len(expected):
            if implicit:
                return frame(1, [20, 21], [1], ["finish_selection"])
            picked = [2, 1][: len(issued)]
            return frame(1, [20, 21], picked, ["select_one"] * (2 - len(picked)) + ["finish_selection"])
        return frame(2, [22, 23], [], ["end_turn", "leave_room"])

    async def exercise() -> None:
        async with await RustEngineSession.launch(EngineOptions(fork=RUST_FORK, repository=REPO_ROOT)) as session:
            await session.install_recipe_vocabulary(rust_vocab.message)
            monkeypatch.setattr(session, "_advance", advance)
            start = await session.start_recipe_run("fixture")
            assert not isinstance(start.body, dict)
            root = start.body.bind(rust_vocab)[0]
            if implicit:
                reply = await session.send_recipe_action(root.revision, 0, selection)
                assert issued == expected
                assert reply.trace.response_bytes == sum(sizes[1:])
                assert reply.trace.native and reply.trace.native["recipe_ffi_ms"] == 2
                return
            prefix, _ = await session.publish_recipe_prefix(root, 0, ())
            assert prefix.legal == (0, 1, "cancel", "submit")
            for pick in selection or ():
                assert pick in prefix.legal
                prefix, _ = await session.publish_recipe_prefix(root, 0, prefix.selection, pick)
            assert prefix.selection == (selection or ())
            reply = await session.send_recipe_action(root.revision, 0, selection)
            assert issued == expected and reply.trace.sequence == 1
            assert reply.trace.response_bytes == sizes[-1]
            assert reply.trace.native and reply.trace.native["recipe_ffi_ms"] == 1
            assert not isinstance(reply.body, dict)
            result = reply.body.bind(rust_vocab, root)[0]
            ledger = _Ledger(root)
            ledger.commit(result, reply.body.successors[0], None, (0, selection, -1.0), 1, None)
            (step,) = ledger.steps
            assert step.observed == _observed_sections(root, result)
            assert step.selection == selection
            assert step.settled_selection == ((0, 1) if required else selection)
            if required:
                assert step.history_picks == 2
                assert step.history_before.parts[0].indices[:2].tolist() == [20, 21]
            assert result.entities.parts[0].indices.tolist() == [2, 22, 23, 4]
            assert root.entities.parts[0].indices.tolist() == [1, 20, 21, 4]

    asyncio.run(exercise())


def test_interrupted_native_advance_rejects_partial_receipt_and_retires_session(
    rust_vocab: RecipeVocabulary, monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def exercise() -> None:
        opts = EngineOptions(fork=RUST_FORK, repository=REPO_ROOT)
        async with await RustEngineSession.launch(opts) as session:
            await session.install_recipe_vocabulary(rust_vocab.message, critic_inputs=True)
            start = await session.start_recipe_run("interrupt-advance")
            assert not isinstance(start.body, dict)
            root, = start.body.bind(rust_vocab)
            # No intermediate successor is authoritative until the whole chain settles.
            def interrupt(handle: int, *args, **kwargs):
                future = asyncio.get_running_loop().create_future()
                future.set_exception(EngineError("lost continuation"))
                return future

            monkeypatch.setattr(session._pool, "submit", interrupt)
            with pytest.raises(EngineError, match="lost continuation"):
                await session.send_recipe_action(root.revision, 0)
            assert not session.can_reuse
            with pytest.raises(EngineError, match="revision"):
                await session.send_recipe_action(root.revision, 0)

    asyncio.run(exercise())
