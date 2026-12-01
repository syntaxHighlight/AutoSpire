import asyncio
import gc
import runpy
import sys
import weakref
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from threading import Event, get_ident
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING

import pytest

from autospire.history import (
    DecisionRef,
    DecisionSnapshot,
    HistoryView,
    PolicyHistoryEntry,
    PolicyInput,
    PolicyRequestResourceError,
    PolicyResourceError,
    SampledAction,
)

if TYPE_CHECKING:
    from autospire.config import HistoryArchitecture
    from autospire.mlx_model.online import _PersistedReadout, _PolicyPreparation


@dataclass(frozen=True)
class _Columns:
    estimated_packed_bytes: int = 1


@dataclass(frozen=True)
class _Scene:
    entities: tuple[object, ...] = ()


@dataclass(frozen=True)
class _Prepared:
    scene: _Scene = _Scene()
    roots: tuple[object, ...] = ()
    scene_tokens: _Columns = _Columns()
    root_tokens: _Columns = _Columns()


@dataclass(frozen=True)
class _Queued:
    seed: int


@dataclass(frozen=True)
class _Sample:
    seed: int


@dataclass(frozen=True)
class _Indexed:
    pass


@dataclass(frozen=True)
class _HostPreparation:
    decision: _Prepared = _Prepared()
    history: tuple[_Columns, ...] = ()
    cache: None = None
    indexed: _Indexed = _Indexed()
    retained: tuple[()] = ()
    indexes_built: int = 0
    indexes_reused: int = 0
    work: int = 3


def _policy_input(run_id: str, revision: int = 0) -> PolicyInput:
    return PolicyInput(
        DecisionSnapshot(DecisionRef(run_id, revision), "native", "catalog", "publication", {}, None), HistoryView(),
    )


def _isolated_scheduler(monkeypatch: pytest.MonkeyPatch) -> type:
    # Load the real scheduler in isolation. These imports bind model-side types and functions
    # whose behavior is replaced by the fake preparation and evaluation below.
    class _SceneEntityCache:
        def __init__(self, budget_bytes: int) -> None:
            pass

        def clear(self) -> None:
            pass

        def metrics(self) -> dict[str, int]:
            return {}

    types = {
        "history": ("CausalCache", "RecurrentPrefix"),
        "inputs": ("PreparedEntityTokens", "SceneRecords"),
        "policy": ("HostPreparer", "PreparedAction", "ScenePolicy"),
        "scene_entity_cache": ("SceneEntityCache", "SceneInput"),
        "transitions": ("PolicyTrainingStep", "PolicyTransitionFrame", "SettledHistoryTokens", "prepare_settled_history"),
    }
    with monkeypatch.context() as patch:
        for name, fields in types.items():
            module = ModuleType(f"autospire.mlx_model.{name}")
            for field in fields:
                setattr(module, field, object)
            if name == "scene_entity_cache":
                module.SceneEntityCache = _SceneEntityCache
            patch.setitem(sys.modules, module.__name__, module)
        source = Path(__file__).resolve().parents[2] / "src/autospire/mlx_model/online.py"
        return runpy.run_path(str(source), run_name="_autospire_online_test")["OnlinePolicy"]


def test_cancelled_request_holds_in_flight_slot_until_device_finishes(monkeypatch: pytest.MonkeyPatch) -> None:
    scheduler = _isolated_scheduler(monkeypatch)

    async def exercise() -> None:
        loop = asyncio.get_running_loop()
        active = asyncio.Event()
        release = Event()
        prepared_calls: list[str] = []

        class _OnlinePolicy(scheduler):
            def _prepare(self, input_: PolicyInput, previous: object) -> _HostPreparation:
                prepared_calls.append(input_.decision.ref.run_id)
                return _HostPreparation()

            def _evaluate(self, batch: list[_Queued], publish: Callable[[int, _Sample, None], None]) -> None:
                if batch[0].seed == 1:
                    loop.call_soon_threadsafe(active.set)
                    if not release.wait(timeout=5):
                        raise TimeoutError("test did not release first device request")
                for index, request in enumerate(batch):
                    publish(index, _Sample(request.seed), None)

        policy = _OnlinePolicy(object(), work_limit=3, maximum_in_flight=1, preparation_workers=0)
        async with policy:
            async with asyncio.TaskGroup() as tasks:
                first = tasks.create_task(policy.choose(_policy_input("first"), 1))
                try:
                    await asyncio.wait_for(active.wait(), timeout=2)
                    second = tasks.create_task(policy.choose(_policy_input("second"), 2))
                    first.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await first
                    assert prepared_calls == ["first"]
                    assert policy._in_flight.locked()
                finally:
                    release.set()
                assert await asyncio.wait_for(second, timeout=2) == _Sample(2)
        assert not policy._in_flight.locked()

    asyncio.run(exercise())


def test_batch_deadline_is_measured_from_first_ready_request(monkeypatch: pytest.MonkeyPatch) -> None:
    scheduler = _isolated_scheduler(monkeypatch)
    evaluated: list[int] = []

    class Policy(scheduler):
        def _prepare(self, input_: PolicyInput, previous: object) -> _HostPreparation:
            return _HostPreparation()

        def _evaluate(self, batch: list[_Queued], publish: Callable[[int, _Sample, None], None]) -> None:
            assert len(batch) == 1
            evaluated.append(batch[0].seed)
            publish(0, _Sample(batch[0].seed), None)

    async def exercise() -> None:
        policy = Policy(object(), work_limit=5, preparation_workers=0, wait_seconds=60)
        put = policy._ready.put

        async def enqueue(request: SimpleNamespace | None) -> None:
            if request is not None:
                request.ready -= 61
            await put(request)

        monkeypatch.setattr(policy._ready, "put", enqueue)
        async with policy:
            results = asyncio.gather(*(policy.choose(_policy_input(str(seed)), seed) for seed in (3, 4, 5)))
            assert await asyncio.wait_for(results, timeout=2) == [_Sample(seed) for seed in (3, 4, 5)]
        assert evaluated == [3, 4, 5]

    asyncio.run(exercise())


@pytest.mark.parametrize(("costs", "limit", "expected"), [
    ((3,) * 40, 120, (tuple(range(40)),)),
    ((8, 5, 5, 3, 7), 10, ((0,), (1, 2), (3, 4))),
], ids=("forty-light-requests", "heavy-carry"))
def test_batch_width_follows_prepared_work(
    monkeypatch: pytest.MonkeyPatch, costs: tuple[int, ...], limit: int, expected: tuple[tuple[int, ...], ...],
) -> None:
    scheduler = _isolated_scheduler(monkeypatch)
    evaluated: list[tuple[int, ...]] = []

    class Policy(scheduler):
        def _prepare(self, input_: PolicyInput, previous: object) -> _HostPreparation:
            return _HostPreparation(work=costs[int(input_.decision.ref.run_id)])

        def _evaluate(self, batch: list[_Queued], publish: Callable[[int, _Sample, None], None]) -> None:
            evaluated.append(tuple(item.seed for item in batch))
            for index, item in enumerate(batch):
                publish(index, _Sample(item.seed), None)

    async def exercise() -> None:
        async with Policy(
            object(), work_limit=limit, wait_seconds=60, maximum_in_flight=len(costs), preparation_workers=0,
        ) as policy:
            requests = asyncio.gather(*(policy.choose(_policy_input(str(seed)), seed) for seed in range(len(costs))))
            assert await asyncio.wait_for(requests, timeout=2) == [_Sample(seed) for seed in range(len(costs))]
        assert tuple(evaluated) == expected

    asyncio.run(exercise())


def test_over_limit_request_returns_its_slot_without_using_device(monkeypatch: pytest.MonkeyPatch) -> None:
    scheduler = _isolated_scheduler(monkeypatch)
    evaluated: list[int] = []

    class Policy(scheduler):
        def _prepare(self, input_: PolicyInput, previous: object) -> _HostPreparation:
            return _HostPreparation(work=input_.decision.ref.revision)

        def _evaluate(self, batch: list[_Queued], publish: Callable[[int, _Sample, None], None]) -> None:
            evaluated.append(batch[0].seed)
            publish(0, _Sample(batch[0].seed), None)

    async def exercise() -> None:
        async with Policy(object(), work_limit=10, maximum_in_flight=1, preparation_workers=0) as policy:
            with pytest.raises(PolicyRequestResourceError, match="rolloutBatchWorkLimit"):
                await policy.choose(_policy_input("over", 11), 1)
            assert await asyncio.wait_for(policy.choose(_policy_input("valid", 10), 2), timeout=2) == _Sample(2)
        assert evaluated == [2]

    asyncio.run(exercise())


def test_target_width_flushes_fifo_without_waiting_for_work_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    scheduler = _isolated_scheduler(monkeypatch)
    evaluated: list[tuple[int, ...]] = []

    class Policy(scheduler):
        def _prepare(self, input_: PolicyInput, previous: object) -> _HostPreparation:
            return _HostPreparation()

        def _evaluate(self, batch: list[_Queued], publish: Callable[[int, _Sample, None], None]) -> None:
            evaluated.append(tuple(item.seed for item in batch))
            for index, item in enumerate(batch):
                publish(index, _Sample(item.seed), None)

    async def exercise() -> None:
        async with Policy(
            object(), work_limit=100, wait_seconds=60, maximum_in_flight=6, preparation_workers=0,
            target_width=2,
        ) as policy:
            requests = asyncio.gather(*(policy.choose(_policy_input(str(seed)), seed) for seed in range(6)))
            assert await asyncio.wait_for(requests, timeout=2) == [_Sample(seed) for seed in range(6)]
        assert evaluated == [(0, 1), (2, 3), (4, 5)]
        assert policy.metrics()["batch_dispatch_reasons"] == {"target_width": 3}

    asyncio.run(exercise())


def test_actor_supply_and_tail_wake_a_partial_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    scheduler = _isolated_scheduler(monkeypatch)

    class Policy(scheduler):
        def _prepare(self, input_: PolicyInput, previous: object) -> _HostPreparation:
            return _HostPreparation()

        def _evaluate(self, batch: list[_Queued], publish: Callable[[int, _Sample, None], None]) -> None:
            assert len(batch) == 1
            publish(0, _Sample(batch[0].seed), None)

    async def exercise() -> None:
        async with Policy(object(), wait_seconds=60, target_width=3, preparation_workers=0) as policy:
            policy.set_producer_count(2)
            assert await asyncio.wait_for(policy.choose(_policy_input("first"), 1), timeout=2) == _Sample(1)
            policy.set_producer_count(3)
            task = asyncio.create_task(policy.choose(_policy_input("last"), 2))
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            assert not task.done()
            policy.set_producer_count(1)
            assert await asyncio.wait_for(task, timeout=2) == _Sample(2)
        assert policy.metrics()["batch_dispatch_reasons"] == {"supply_shortfall": 1, "group_tail": 1}

    asyncio.run(exercise())


def test_completed_row_reaches_its_slot_while_batch_is_still_running(monkeypatch: pytest.MonkeyPatch) -> None:
    scheduler = _isolated_scheduler(monkeypatch)

    async def exercise() -> None:
        allow_slow = Event()
        third_prepared = asyncio.Event()

        class Policy(scheduler):
            def _prepare(self, input_: PolicyInput, previous: object) -> _HostPreparation:
                if input_.decision.ref.run_id == "third":
                    third_prepared.set()
                    return _HostPreparation(work=6)
                return _HostPreparation()

            def _evaluate(self, batch: list[_Queued], publish: Callable[[int, _Sample, None], None]) -> None:
                if [item.seed for item in batch] == [3]:
                    publish(0, _Sample(3), None)
                    return
                assert [item.seed for item in batch] == [1, 2]
                publish(1, _Sample(2), None)
                if not allow_slow.wait(timeout=5):
                    raise TimeoutError("test did not release slow request")
                publish(0, _Sample(1), None)

        policy = Policy(object(), work_limit=6, maximum_in_flight=2, preparation_workers=0, wait_seconds=60)
        async with policy:
            async with asyncio.TaskGroup() as tasks:
                slow = tasks.create_task(policy.choose(_policy_input("slow"), 1))
                ordinary = tasks.create_task(policy.choose(_policy_input("ordinary"), 2))
                try:
                    assert await asyncio.wait_for(ordinary, timeout=2) == _Sample(2)
                    assert not slow.done()
                    assert set(policy._cache) == {"ordinary"}
                    policy.finish("ordinary")
                    third = tasks.create_task(policy.choose(_policy_input("third"), 3))
                    await asyncio.wait_for(third_prepared.wait(), timeout=2)
                    assert not slow.done()
                finally:
                    allow_slow.set()
                assert await asyncio.wait_for(slow, timeout=2) == _Sample(1)
                assert await asyncio.wait_for(third, timeout=2) == _Sample(3)
                assert set(policy._cache) == {"slow", "third"}
                assert policy._early_rows == 1

    asyncio.run(exercise())


def test_stale_decision_is_rejected_before_host_preparation(monkeypatch: pytest.MonkeyPatch) -> None:
    scheduler = _isolated_scheduler(monkeypatch)
    prepared: list[tuple[int, object]] = []

    class Policy(scheduler):
        def _prepare(self, input_: PolicyInput, previous: object) -> _HostPreparation:
            prepared.append((input_.decision.ref.revision, previous))
            return _HostPreparation()

        def _evaluate(self, batch: list[_Queued], publish: Callable[[int, _Sample, None], None]) -> None:
            publish(0, _Sample(batch[0].seed), None)

    async def exercise() -> None:
        async with Policy(object(), target_width=1, maximum_in_flight=1, preparation_workers=0) as policy:
            assert await policy.choose(_policy_input("slot", 2), 1) == _Sample(1)
            with pytest.raises(ValueError, match="older than the slot's cached revision"):
                await policy.choose(_policy_input("slot"), 2)
            assert prepared == [(2, None)]
            policy.finish("slot")
            assert await policy.choose(_policy_input("slot"), 3) == _Sample(3)
            assert prepared == [(2, None), (0, None)]

    asyncio.run(exercise())


def test_finished_attempt_cannot_commit_to_retried_slot(monkeypatch: pytest.MonkeyPatch) -> None:
    scheduler = _isolated_scheduler(monkeypatch)

    async def exercise() -> None:
        loop = asyncio.get_running_loop()
        old_in_device = asyncio.Event()
        allow_old = Event()
        readouts: list[object] = []

        class Policy(scheduler):
            def _prepare(self, input_: PolicyInput, previous: object) -> _HostPreparation:
                readouts.append(previous)
                return _HostPreparation()

            def _evaluate(self, batch: list[_Queued], publish: Callable[[int, _Sample, None], None]) -> None:
                seed = batch[0].seed
                if seed == 1:
                    loop.call_soon_threadsafe(old_in_device.set)
                    if not allow_old.wait(timeout=5):
                        raise TimeoutError("test did not release the old attempt")
                publish(0, _Sample(seed), None)

        async with Policy(object(), wait_seconds=0, maximum_in_flight=1, preparation_workers=0) as policy:
            async with asyncio.TaskGroup() as tasks:
                late = tasks.create_task(policy.choose(_policy_input("slot"), 1))
                try:
                    await asyncio.wait_for(old_in_device.wait(), timeout=2)
                    policy.finish("slot")
                    retry = tasks.create_task(policy.choose(_policy_input("slot"), 2))
                    await asyncio.sleep(0)
                finally:
                    allow_old.set()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(late, timeout=2)
                assert await asyncio.wait_for(retry, timeout=2) == _Sample(2)
                assert readouts == [None, None]
                assert policy.metrics()["count"] == 1

    asyncio.run(exercise())


def test_ready_inference_precedes_waiting_training_on_the_same_device(monkeypatch: pytest.MonkeyPatch) -> None:
    scheduler = _isolated_scheduler(monkeypatch)

    async def exercise() -> None:
        loop = asyncio.get_running_loop()
        first_in_device = asyncio.Event()
        allow_first = Event()
        operations: list[tuple[int, int]] = []

        class Policy(scheduler):
            def _prepare(self, input_: PolicyInput, previous: object) -> _HostPreparation:
                return _HostPreparation()

            def _evaluate(self, batch: list[_Queued], publish: Callable[[int, _Sample, None], None]) -> None:
                seed = batch[0].seed
                operations.append((seed, get_ident()))
                if seed == 1:
                    loop.call_soon_threadsafe(first_in_device.set)
                    if not allow_first.wait(timeout=5):
                        raise TimeoutError("test did not release first inference")
                publish(0, _Sample(seed), None)

        def train() -> str:
            operations.append((3, get_ident()))
            return "trained"

        async with Policy(
            object(), wait_seconds=0, target_width=1, preparation_workers=0, debug_validation=True,
        ) as policy:
            async with asyncio.TaskGroup() as tasks:
                first = tasks.create_task(policy.choose(_policy_input("first"), 1))
                try:
                    await asyncio.wait_for(first_in_device.wait(), timeout=2)
                    training = tasks.create_task(policy.run_training_packet(train))
                    await asyncio.sleep(0)
                    second = tasks.create_task(policy.choose(_policy_input("second"), 2))
                    await asyncio.sleep(0)
                finally:
                    allow_first.set()
                assert await asyncio.wait_for(first, timeout=2) == _Sample(1)
                assert await asyncio.wait_for(second, timeout=2) == _Sample(2)
                assert await asyncio.wait_for(training, timeout=2) == "trained"
        assert [operation for operation, _ in operations] == [1, 2, 3]
        assert len({device for _, device in operations}) == 1
        trace = policy.metrics()["device_dispatch_trace"]
        assert [packet["kind"] for packet in trace] == ["inference", "inference", "training"]
        assert trace[0]["width"] == trace[1]["width"] == 1
        for packet in trace:
            assert packet["ready_monotonic_s"] <= packet["start_monotonic_s"] <= packet["end_monotonic_s"]
        assert trace[2]["ready_monotonic_s"] <= trace[1]["start_monotonic_s"]
        assert trace[1]["end_monotonic_s"] <= trace[2]["start_monotonic_s"]

    asyncio.run(exercise())


def test_repeated_cancellation_waits_for_started_training_packet(monkeypatch: pytest.MonkeyPatch) -> None:
    scheduler = _isolated_scheduler(monkeypatch)

    async def exercise() -> None:
        loop = asyncio.get_running_loop()
        entered = asyncio.Event()
        allow_finish = Event()
        completed: list[bool] = []

        def train() -> None:
            loop.call_soon_threadsafe(entered.set)
            if not allow_finish.wait(timeout=5):
                raise TimeoutError("test did not release training")
            completed.append(True)

        async with scheduler(object(), preparation_workers=0) as policy:
            packet = asyncio.create_task(policy.run_training_packet(train))
            try:
                await asyncio.wait_for(entered.wait(), timeout=2)
                packet.cancel("first cancellation")
                await asyncio.sleep(0)
                packet.cancel("second cancellation")
                await asyncio.sleep(0)
                await asyncio.sleep(0)
                assert not packet.done()
                assert not completed
            finally:
                allow_finish.set()
            with pytest.raises(asyncio.CancelledError, match="first cancellation"):
                await asyncio.wait_for(packet, timeout=2)
            assert completed == [True]
            assert await policy.run_training_packet(lambda: "next packet") == "next packet"

    asyncio.run(exercise())


@pytest.mark.metal
@pytest.mark.parametrize("architecture", ["gru", "transformer"])
def test_online_causal_state_extends_only_the_settled_suffix(architecture: HistoryArchitecture) -> None:
    import mlx.core as mx

    from autospire.actions import ActionRoot, ActionSpace, CompleteAction
    from autospire.config import ModelConfig
    from autospire.mlx_model.inputs import EntityVocabulary, known
    from autospire.mlx_model.online import OnlinePolicy
    from autospire.mlx_model.policy import ScenePolicy

    vocabulary = EntityVocabulary.from_catalog({"definitions": [], "accepted_tag_vocabulary": []}, "a" * 64)
    model = ScenePolicy(vocabulary, ModelConfig(16, 2, 4, 1, 1, 1, history_architecture=architecture))
    mx.eval(model.parameters())
    action = CompleteAction("leave", scope="room")
    actions = ActionSpace([ActionRoot(action=action), ActionRoot(action=CompleteAction("end_turn"))])
    decisions = tuple(
        DecisionSnapshot(
            DecisionRef("slot", revision), f"native-{revision}", "catalog", "publication",
            {"player": {"hp": known(30 - revision)}, "scene": {"type": "map"}}, actions,
        )
        for revision in range(4)
    )
    history: HistoryView[PolicyHistoryEntry] = HistoryView()
    inputs = [PolicyInput(decisions[0], history)]
    for before, after in zip(decisions, decisions[1:]):
        history = history.with_entry(PolicyHistoryEntry(
            before.ref, before.observation, action, actions, after.ref, after.observation,
        ))
        inputs.append(PolicyInput(after, history))

    class Policy(OnlinePolicy):
        prepared_history_lengths: list[int]

        def _prepare(self, input: PolicyInput, previous: _PersistedReadout | None) -> _PolicyPreparation:
            prepared = super()._prepare(input, previous)
            self.prepared_history_lengths.append(len(prepared.history))
            return prepared

    async def exercise() -> None:
        async with (
            Policy(model, target_width=1, preparation_workers=0, debug_validation=True) as incremental,
            OnlinePolicy(model, target_width=1, preparation_workers=0, debug_validation=True) as replay,
        ):
            incremental.prepared_history_lengths = []
            for input_ in (inputs[0], inputs[2], inputs[3]):
                result = await incremental.choose(input_, 13)
                reference = await replay.choose(input_, 13)
                replay.finish("slot")
                assert result.action == reference.action
                assert result.log_probability == pytest.approx(reference.log_probability, abs=1e-6)
            assert incremental.prepared_history_lengths == [0, 2, 1]

    asyncio.run(exercise())


@pytest.mark.metal
@pytest.mark.parametrize("oversized_scene_key", [False, True])
def test_scene_cache_reuses_rows_and_samples_over_budget(
    monkeypatch: pytest.MonkeyPatch, oversized_scene_key: bool,
) -> None:
    from collections.abc import Sequence

    import mlx.core as mx

    from autospire.actions import ActionRoot, ActionSpace, CompleteAction
    from autospire.config import ModelConfig
    from autospire.json_types import JSONObject, json_object
    from autospire.mlx_model import inputs as model_inputs
    from autospire.mlx_model.inputs import EntityVocabulary, known
    from autospire.mlx_model.online import OnlinePolicy
    from autospire.mlx_model.policy import Decision, ScenePolicy

    vocabulary = EntityVocabulary.from_catalog({"definitions": [], "accepted_tag_vocabulary": []}, "a" * 64)
    model = ScenePolicy(vocabulary, ModelConfig(16, 2, 4, 1, 1, 1, history_architecture="gru"))
    mx.eval(model.parameters())
    actions = ActionSpace([
        ActionRoot(action=CompleteAction("leave", scope="room")), ActionRoot(action=CompleteAction("end_turn")),
    ])
    inputs = [
        PolicyInput(DecisionSnapshot(
            DecisionRef(str(index), 0), "native", "catalog", "publication",
            {"player": {"hp": known(hp)}, "scene": {"type": "map", "detail": "x" * 96}}, actions,
        ), HistoryView())
        for index, hp in enumerate((30, 30, 31))
    ]

    def failed_sample(
        decisions: Sequence[Decision], seeds: Sequence[int], **options: object,
    ) -> list[SampledAction]:
        raise RuntimeError("sample failed")

    async def exercise() -> None:
        async with OnlinePolicy(model, wait_seconds=0, preparation_workers=0, scene_cache_bytes=0) as baseline:
            initial = inputs[0].decision
            successor = replace(inputs[-1].decision, ref=DecisionRef(initial.ref.run_id, 1))
            settled = PolicyHistoryEntry(
                initial.ref, initial.observation, CompleteAction("leave", scope="room"), actions,
                successor.ref, successor.observation,
            )
            prepared = baseline._prepare(PolicyInput(successor, HistoryView.from_entries((settled,))), None)
            assert [tokens.count for tokens in prepared.history] == [3]
            # Two scene entities, four history slots, and three action readouts.
            assert prepared.work == 9 + 9 * 9 // 32 + 3 + 2
            expected = [await baseline.choose(item, seed) for seed, item in enumerate(inputs)]

        if oversized_scene_key:
            content_key = model_inputs._token_content_key

            def key_with_oversized_scene(parts: list[tuple[str, str | None, JSONObject]]) -> bytes:
                key = content_key(parts)
                return key * 3 if parts[0][0] == "scene" else key

            monkeypatch.setattr(model_inputs, "_token_content_key", key_with_oversized_scene)

        # One vector fits. When the first key exceeds the budget, the later player row is admitted.
        async with OnlinePolicy(model, wait_seconds=0, preparation_workers=0, scene_cache_bytes=128) as cached:
            with monkeypatch.context() as patch:
                patch.setattr(model, "sample_batch", failed_sample)
                with pytest.raises(RuntimeError, match="sample failed"):
                    await cached.choose(inputs[0], 0)
            failed = json_object(cached.metrics()["scene_entity_cache"], "scene entity cache")
            assert failed["resident"] == 0

            actual = [await cached.choose(item, seed) for seed, item in enumerate(inputs)]
            assert all(item.scene_keys is None for item in expected)
            assert actual[0].scene_keys is not None and actual[0].scene_keys == actual[1].scene_keys
            assert actual[2].scene_keys is not None and actual[2].scene_keys != actual[0].scene_keys
            stats = json_object(cached.metrics()["scene_entity_cache"], "scene entity cache")
            assert stats["resident"] == 1
            assert stats["vector_bytes"] == 64
            assert stats["key_bytes"] == 32
            assert stats["requested"] == 6
            assert stats["encoded"] == (5 if oversized_scene_key else 4)
            assert [item.action for item in actual] == [item.action for item in expected]
            assert [item.log_probability for item in actual] == pytest.approx(
                [item.log_probability for item in expected], abs=1e-6,
            )

        cleared = json_object(cached.metrics()["scene_entity_cache"], "scene entity cache")
        assert cleared["resident"] == cleared["vector_bytes"] == cleared["key_bytes"] == 0

    asyncio.run(exercise())


@pytest.mark.metal
def test_history_budget_preserves_other_active_runs_and_releases_at_end() -> None:
    import mlx.core as mx

    from autospire.mlx_model.history import CausalCache
    from autospire.mlx_model.online import OnlinePolicy

    async def exercise() -> None:
        policy = OnlinePolicy(object(), history_cache_bytes=8)
        cache = CausalCache(count=1, latest=mx.zeros((1,), dtype=mx.float32))

        def request(run_id: str) -> SimpleNamespace:
            return SimpleNamespace(boundary=DecisionRef(run_id, 1), indexed=_Indexed(), retained=())

        async with policy:
            policy._remember(request("first"), cache)
            policy._remember(request("second"), cache)
            with pytest.raises(PolicyResourceError, match="onlineHistoryCacheMiB"):
                policy._remember(request("third"), cache)
            assert set(policy._cache) == {"first", "second"}
            policy._remember(request("first"), cache)
            assert policy._cache_bytes == 8
            policy.finish("first")
            policy._remember(request("third"), cache)
            assert set(policy._cache) == {"second", "third"}
        assert not policy._cache

    asyncio.run(exercise())


def test_indexed_endpoints_follow_active_runs_without_displacing_readouts(monkeypatch: pytest.MonkeyPatch) -> None:
    scheduler = _isolated_scheduler(monkeypatch)

    async def exercise() -> None:
        endpoint = _Indexed()
        first = SimpleNamespace(boundary=DecisionRef("first", 1), indexed=endpoint, retained=())
        second = SimpleNamespace(boundary=DecisionRef("second", 1), indexed=endpoint, retained=())
        readout = SimpleNamespace(bytes=4)
        async with scheduler(object(), history_cache_bytes=8) as policy:
            policy._remember(first, readout)
            assert policy._cache["first"].indexed is endpoint
            policy._remember(second, readout)
            assert policy._cache["first"].indexed is policy._cache["second"].indexed is endpoint
            assert policy._cache["first"].cache is policy._cache["second"].cache is readout
            assert policy._cache_bytes == 8
            policy.finish("first")
            assert set(policy._cache) == {"second"}
        assert not policy._cache

        async with scheduler(object(), history_cache_bytes=0) as policy:
            policy._remember(first, None)
            assert policy._cache["first"].indexed is endpoint
            assert policy._cache_bytes == 0

    asyncio.run(exercise())


@pytest.mark.metal
@pytest.mark.parametrize("workers", [0, 1])
def test_finished_run_does_not_remain_referenced_by_idle_scheduler(workers: int) -> None:
    from autospire.mlx_model.online import OnlinePolicy

    @dataclass
    class Cache:
        count: int = 1
        bytes: int = 1

    class Policy(OnlinePolicy):
        reference: weakref.ReferenceType[Cache]
        references: list[weakref.ReferenceType[Cache]]

        def _prepare(self, input: PolicyInput, previous: object) -> _HostPreparation:
            return _HostPreparation()

        def _evaluate(self, batch: list[_Queued], publish: Callable[[int, _Sample, Cache], None]) -> None:
            cache = Cache(bytes=batch[0].seed)
            self.reference = weakref.ref(cache)
            self.references.append(self.reference)
            for index, item in enumerate(batch):
                publish(index, _Sample(item.seed), cache)

    async def exercise() -> None:
        policy = Policy(object(), wait_seconds=0, preparation_workers=workers)
        policy.references = []
        async with policy:
            await policy.choose(_policy_input("one"), 1)
            policy.finish("one")
            await asyncio.sleep(0)
            gc.collect()
            assert policy.reference() is None

        limited = Policy(object(), wait_seconds=0, preparation_workers=workers, history_cache_bytes=1)
        limited.references = []
        try:
            async with limited:
                await limited.choose(_policy_input("two"), 1)
                await limited.choose(_policy_input("two"), 2)
        except PolicyResourceError as error:
            gc.collect()
            assert all(reference() is None for reference in limited.references)
            assert "onlineHistoryCacheMiB" in str(error)
        else:
            pytest.fail("history budget exhaustion did not abort the request")

    asyncio.run(exercise())


@pytest.mark.metal
def test_finite_and_composed_rows_keep_their_own_sampling_stream() -> None:
    import mlx.core as mx

    from autospire.actions import (
        PENDING_CARDS,
        ActionRoot,
        ActionSpace,
        CardSelection,
        CompleteAction,
    )
    from autospire.config import ModelConfig
    from autospire.mlx_model.inputs import EntityVocabulary, SceneRecords
    from autospire.mlx_model.policy import ScenePolicy

    mx.random.seed(108)
    vocabulary = EntityVocabulary.from_catalog({"definitions": [], "accepted_tag_vocabulary": []}, "b" * 64)
    model = ScenePolicy(vocabulary, ModelConfig(16, 2, 2, 1, 1, 1))
    scene = SceneRecords.from_observation({
        "player": {},
        "scene": {"type": "card_select", "selection": {"candidates": [
            {"kind": "inline", "card": {"key": key}} for key in ("a", "b", "c", "d")
        ]}},
    })
    finite = ActionSpace([ActionRoot(action=CompleteAction("leave", scope="room")),
                          ActionRoot(action=CompleteAction("end_turn"))])
    composition = ActionSpace([ActionRoot(composition=PENDING_CARDS)], {
        PENDING_CARDS: CardSelection(("a", "b", "c", "d"), 2, 4, ordered=True),
    })
    preparation = [model.host.action(scene, space) for space in (composition, finite, composition, finite)]
    readout = model.history.empty_history(model.compute_dtype)
    decisions = model.decisions(preparation, [readout] * len(preparation))
    seeds = (201, 17, 1052, 208)
    independent = [model.sample_batch([row], [seed])[0] for row, seed in zip(decisions, seeds, strict=True)]
    delivered: list[tuple[int, SampledAction]] = []
    actual = model.sample_batch(decisions, seeds, on_sample=lambda index, data: delivered.append((index, data)))
    assert actual == independent
    assert sorted(delivered) == list(enumerate(actual))
    for row, sample in zip(decisions, actual, strict=True):
        assert model.log_probability(sample.action, row).item() == pytest.approx(sample.log_probability, abs=1e-6)


@pytest.mark.metal
def test_training_routes_keep_expanded_roots_and_ordered_choice_scores(monkeypatch: pytest.MonkeyPatch) -> None:
    from collections.abc import Sequence
    from math import exp

    import mlx.core as mx

    from autospire.actions import (
        CANCEL_ACTION,
        CANCEL_TOKEN,
        LIST_END,
        PENDING_CARDS,
        ActionPrefix,
        ActionRoot,
        ActionSpace,
        ActionToken,
        CardSelection,
        CompleteAction,
        Composition,
    )
    from autospire.config import ModelConfig
    from autospire.mlx_model.inputs import EntityVocabulary, SceneRecords
    from autospire.mlx_model.policy import ScenePolicy, model_roots
    from autospire.mlx_model.transitions import PolicyTrainingStep

    def submit(*keys: str) -> CompleteAction:
        return CompleteAction("choose", selected=keys, control="submit")

    def selected(key: str) -> ActionToken:
        return ActionToken("object", role="selected_card", key=key)

    keys = ("c", "a", "d", "b")
    scene = SceneRecords.from_observation({
        "player": {}, "scene": {"type": "card_select", "selection": {"candidates": [
            {"kind": "inline", "card": {"key": key}} for key in keys
        ]}},
    })
    end = CompleteAction("end_turn")
    leave = CompleteAction("leave", scope="room")
    finite_roots = (ActionRoot(action=end), ActionRoot(action=leave))
    finite = ActionSpace(finite_roots)
    composition = ActionRoot(composition=PENDING_CARDS)
    bounded = ActionSpace((finite_roots[0], composition, finite_roots[1]), {
        PENDING_CARDS: CardSelection(keys, 0, 1, ordered=False, cancelable=True),
    })
    ordered = ActionSpace((composition,), {
        PENDING_CARDS: CardSelection(keys, 2, 4, ordered=True, cancelable=True),
    })

    def unexpected_hash(action: CompleteAction) -> int:
        raise AssertionError(f"Finite roots were rehashed: {action}")

    with monkeypatch.context() as patch:
        patch.setattr(CompleteAction, "__hash__", unexpected_hash)
        assert tuple(root.action for root in model_roots(finite)) == (end, leave)

    mx.random.seed(109)
    vocabulary = EntityVocabulary.from_catalog({"definitions": [], "accepted_tag_vocabulary": []}, "b" * 64)
    model = ScenePolicy(vocabulary, ModelConfig(16, 2, 2, 1, 1, 1))
    preparations = [model.host.action(scene, space) for space in (finite, bounded, ordered)]
    assert tuple(root.action for root in preparations[1].roots) == (end, CANCEL_ACTION, submit(),
                                                                  *(submit(key) for key in keys), leave)
    readout = model.history.empty_history(model.compute_dtype)
    decisions = model.decisions(preparations, [readout] * len(preparations))
    assert sum(exp(logp) for logp in decisions[1].root_logp.tolist()) == pytest.approx(1.0, abs=1e-6)

    cases = ((0, leave), (1, submit("d")), (1, CANCEL_ACTION), (1, submit()),
             (2, submit("d", "b", "a", "c")), (2, CANCEL_ACTION))
    completed = ActionSpace.completed_composition
    binding_calls: list[CompleteAction] = []

    def record_binding(space: ActionSpace, action: CompleteAction) -> tuple[Composition, tuple[int, ...]] | None:
        binding_calls.append(action)
        return completed(space, action)

    with monkeypatch.context() as patch:
        patch.setattr(ActionSpace, "completed_composition", record_binding)
        steps = [PolicyTrainingStep.from_transition(scene, scene, preparations[index].space, action)
                 for index, action in cases]
    assert binding_calls == [action for index, action in cases if index != 0]
    ordered_fields = [row.token.components[0].record.fields for row in steps[-2].action_tokens]
    assert [fields.get("selection_ordinal") for fields in ordered_fields] == [None, 0, 1, 2, 3, None]

    expected = [model.log_probability(action, decisions[index]).item() for index, action in cases]
    inspect = ActionSpace.inspect
    binding_calls.clear()
    lookups: list[ActionToken] = []

    class Choices(tuple[ActionToken, ...]):
        def __contains__(self, value: object) -> bool:
            raise AssertionError(f"A bound candidate received a membership scan: {value}")

        def index(self, value: ActionToken, start: int = 0, stop: int = sys.maxsize) -> int:
            lookups.append(value)
            return super().index(value, start, stop)

    def record_choices(space: ActionSpace, prefix: Sequence[ActionToken], root: ActionRoot | None = None) -> ActionPrefix:
        result = inspect(space, prefix, root)
        return replace(result, tokens=Choices(result.tokens)) if space is ordered else result

    with monkeypatch.context() as patch:
        patch.setattr(ActionSpace, "completed_composition", record_binding)
        patch.setattr(ActionSpace, "inspect", record_choices)
        work = [model.host.prepare_work(step, include_difference=False) for step in steps]

    assert binding_calls == [cases[-2][1], CANCEL_ACTION]
    assert lookups == [selected(key) for key in ("d", "b", "a", "c")] + [CANCEL_TOKEN]
    routes = [entry.route for entry in work]
    assert [route.root_index if route is not None else None for route in routes] == [1, 5, 1, 2, 0, 0]
    assert all(route is not None and route.suffixes == () for route in routes[:4])
    ordered_route, cancel_route = routes[-2:]
    assert ordered_route is not None and cancel_route is not None
    d, b, a, c = (selected(key) for key in ("d", "b", "a", "c"))
    prefix = composition.prefix
    branches = [(suffix.prefix, suffix.options, suffix.chosen) for suffix in ordered_route.suffixes]
    assert branches == [
        (prefix, (CANCEL_TOKEN, c, a, d, b), 3),
        ((*prefix, d), (c, a, b), 2),
        ((*prefix, d, b), (LIST_END, c, a), 2),
        ((*prefix, d, b, a), (LIST_END, c), 1),
    ]
    assert [(suffix.prefix, suffix.options, suffix.chosen) for suffix in cancel_route.suffixes] == [
        (prefix, (CANCEL_TOKEN, c, a, d, b), 0),
    ]

    requests = tuple(((step,), (0,), (True,), False) for step in steps)
    plan = model.prepare_training_batch(requests)
    for (scores, _), expected_logp in zip(model.training_batch_losses(requests, plan=plan), expected, strict=True):
        assert scores[0] is not None
        assert scores[0].item() == pytest.approx(expected_logp, abs=1e-6)
