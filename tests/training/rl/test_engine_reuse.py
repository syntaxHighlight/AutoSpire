"""Healthy terminal reuse at the training seam, using only in-memory transports."""

import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from autospire.encoding.tensors import Vocabulary
from autospire.game.actions import ActionSpace
from autospire.game.observation import Observation, ObservationAdapter, ProtocolError
from autospire.policy.model import PolicyConfig, PolicyModel
from autospire.training.rl.actor import ActorCritic
from autospire.training.rl.config import TrainConfig, config_from_dict, signature
from autospire.training.rl.evaluation import evaluate
from autospire.training.rl.rollout import GameSession, ParallelCollector


def states() -> tuple[dict[str, Any], dict[str, Any]]:
    root = Path(__file__).parents[2] / "fixtures/protocol"
    before: dict[str, Any] = json.loads((root / "map.json").read_text())["before"]
    terminal: dict[str, Any] = json.loads((root / "terminal.json").read_text())["state"]
    before["context"].update(act=1, floor=0)
    return before, terminal


class MemoryEngine:
    def __init__(self, *, steps: int = 1, victory: bool = True,
                 fail_start: int | None = None, fail_submit: bool = False) -> None:
        self.steps, self.victory = steps, victory
        self.fail_start, self.fail_submit = fail_start, fail_submit
        self.requests: list[dict[str, Any]] = []
        self.current: dict[str, Any] | None = None
        self.count = 0
        self.closed = False

    def request(self, command: dict[str, Any]) -> dict[str, Any]:
        assert not self.closed
        self.requests.append(dict(command))
        if len(self.requests) == self.fail_start:
            raise ProtocolError("start failed")
        self.count = 0
        self.current = deepcopy(states()[0])
        return self.current

    def submit(self, prefix: tuple[str, ...], *, revision: str) -> dict[str, Any]:
        assert not self.closed and self.current is not None
        ActionSpace.from_response(self.current).command(prefix, revision=revision)
        if self.fail_submit:
            raise ProtocolError("submit failed")
        self.count += 1
        self.current = deepcopy(states()[self.count == self.steps])
        self.current["context"].update(act=1, floor=self.count)
        if self.count == self.steps:
            self.current["victory"] = self.victory
        return self.current

    def close(self) -> None:
        self.closed = True


def advance(session: GameSession) -> None:
    observation, space = session.prepare()
    session.apply(observation, space, next(iter(space.commands)), 0.0, 0.0)


def actor() -> ActorCritic:
    adapter = ObservationAdapter(game_build="24724944", ascension=0)
    observations = [adapter.encode(state) for state in states()]
    return ActorCritic(PolicyModel(PolicyConfig(
        vocabulary=Vocabulary.from_observations(observations),
        dimension=16, encoder_layers=1, heads=2,
    )))


@pytest.mark.parametrize("victory", [True, False])
@pytest.mark.parametrize("reuse", [True, False])
def test_normal_terminal_reuse_and_fresh_mode(
    victory: bool, reuse: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    engines: list[MemoryEngine] = []

    def factory() -> MemoryEngine:
        engine = MemoryEngine(victory=victory)
        engines.append(engine)
        return engine

    session = GameSession(factory, reuse_engine=reuse)
    first_adapter = session.adapter
    original_encode = first_adapter.encode
    encoded: list[tuple[str, str, str, int]] = []

    def encode(raw: dict[str, Any]) -> Observation:
        observation = original_encode(raw)
        assert observation.game_build == "24724944"
        assert session.adapter.ascension == 0
        encoded.append((session.character, session.seed,
                        raw["decision"], raw["context"]["floor"]))
        return observation

    monkeypatch.setattr(first_adapter, "encode", encode)
    session.start("Ironclad", "first")
    advance(session)
    result = session.finish()
    assert result is not None and result.victory is victory
    assert result.reward == pytest.approx(float(victory) + 0.005)
    assert not session.active and engines[0].closed is not reuse
    assert session.finish() == result
    session.smith_cancellations = session.smith_reentry_blocks = 4
    session.crystal_sessions = session.crystal_actions = 4
    session.crystal_runs.append({"old": True})
    session.start("Silent", "second")
    assert len(engines) == (1 if reuse else 2)
    assert engines[-1].requests[-1] == {
        "cmd": "start_run", "character": "Silent", "seed": "second", "ascension": 0,
        **({"reuse_completed_run": True} if reuse else {}),
    }
    assert session.active and session.adapter is first_adapter
    assert session.actions == [] and session.last_action is None
    assert session.submitted_actions == session.received_actions == 0
    assert session.total_submitted_actions == session.total_received_actions == 1
    assert session.total_reward == 0 and session.progress.floors == 0
    assert not session.progress.ended
    assert session.smith_cancellations == session.smith_reentry_blocks == 0
    assert session.crystal_sessions == session.crystal_actions == 0
    assert session.crystal_runs == []
    assert result.seed == "first" and result.actions == 1 and result.crystal_runs == []
    advance(session)
    assert session.finish() is not None
    assert session.adapter.encode is encode
    assert set(encoded) == {
        ("Ironclad", "first", "map_select", 0),
        ("Ironclad", "first", "game_over", 1),
        ("Silent", "second", "map_select", 0),
        ("Silent", "second", "game_over", 1),
    }
    assert session.total_submitted_actions == session.total_received_actions == 2
    session.close()
    assert engines[-1].closed and session.client is None


@pytest.mark.parametrize("failed_start", [1, 2])
def test_start_failure_retires_without_retry(failed_start: int) -> None:
    engine = MemoryEngine(fail_start=failed_start)
    calls = 0

    def factory() -> MemoryEngine:
        nonlocal calls
        calls += 1
        return engine

    session = GameSession(factory, reuse_engine=True)
    if failed_start == 2:
        session.start("Ironclad", "first")
        advance(session)
        session.finish()
    with pytest.raises(ProtocolError, match="start failed"):
        session.start("Silent", "failed")
    assert calls == 1 and len(engine.requests) == failed_start
    assert engine.closed and session.client is None
    assert session.seed == "failed" and not session.active


def test_submit_failure_retires_and_preserves_diagnostic() -> None:
    engine = MemoryEngine(fail_submit=True)
    session = GameSession(lambda: engine, reuse_engine=True)
    session.start("Ironclad", "first")
    with pytest.raises(ProtocolError, match="submit failed"):
        advance(session)
    assert engine.closed and session.client is None
    assert session.submitted_actions == 1 and session.received_actions == 0
    assert session.diagnostic()["last_attempted_action"] is not None
    assert session.diagnostic()["last_response"] is not None


@pytest.mark.parametrize("reuse", [True, False])
def test_local_action_validation_keeps_legacy_recovery(reuse: bool) -> None:
    engine = MemoryEngine()
    session = GameSession(lambda: engine, reuse_engine=reuse)
    session.start("Ironclad", "first")
    observation, space = session.prepare()
    with pytest.raises(ProtocolError, match="illegal action prefix"):
        session.apply(observation, space, ("invalid",), 0.0, 0.0)
    assert engine.closed is reuse
    assert session.active is not reuse
    assert engine.count == session.submitted_actions == session.received_actions == 0
    if not reuse:
        advance(session)
        assert session.finish() is not None


def test_terminal_without_successful_finish_does_not_reuse() -> None:
    engines: list[MemoryEngine] = []

    def factory() -> MemoryEngine:
        engine = MemoryEngine()
        engines.append(engine)
        return engine

    session = GameSession(factory, reuse_engine=True)
    session.start("Ironclad", "first")
    advance(session)
    assert session.result().victory
    session.start("Silent", "second")
    assert len(engines) == 2 and engines[0].closed
    assert "reuse_completed_run" not in engines[1].requests[-1]
    session.close()


@pytest.mark.parametrize("damage", ["count", "pending_crystal", "victory", "reward"])
def test_unhealthy_terminal_is_retired(damage: str) -> None:
    engine = MemoryEngine()
    session = GameSession(lambda: engine, reuse_engine=True)
    session.start("Ironclad", "first")
    advance(session)
    assert session.state is not None
    if damage == "count":
        session.submitted_actions += 1
    elif damage == "pending_crystal":
        session._crystal_inventory = {"pending": True}
    elif damage == "victory":
        session.state["victory"] = "invalid"
    else:
        session.progress.ended = False
    with pytest.raises(ProtocolError):
        session.finish()
    assert engine.closed and session.client is None


def test_true_game_budget_truncation_retires() -> None:
    engine = MemoryEngine(steps=2)
    session = GameSession(lambda: engine, reuse_engine=True, max_actions=1)
    session.start("Ironclad", "first")
    advance(session)
    assert session.finish() is None
    result = session.finish(truncate_at_limit=True)
    assert result is not None and result.truncated and not result.victory
    assert engine.closed and session.client is None
    assert session.result() == result


def test_restart_of_unfinished_run_uses_fresh_client() -> None:
    engines: list[MemoryEngine] = []

    def factory() -> MemoryEngine:
        engine = MemoryEngine(steps=2)
        engines.append(engine)
        return engine

    session = GameSession(factory, reuse_engine=True)
    session.start("Ironclad", "first")
    advance(session)
    session.start("Silent", "second")
    assert len(engines) == 2 and engines[0].closed
    assert "reuse_completed_run" not in engines[1].requests[-1]
    session.close()


def test_training_round_tail_keeps_current_game_and_monotonic_counts() -> None:
    engine = MemoryEngine(steps=3)
    collector = ParallelCollector(lambda: engine, num_envs=1, seed=4, reuse_engine=True)
    policy = actor()
    try:
        for count in (1, 2):
            rows = collector.collect(policy, 1)
            assert rows[-1].truncated and not rows[-1].terminated
            assert collector.sessions[0].active and not engine.closed
            assert collector.action_counts() == (count, count)
            assert len(engine.requests) == 1 and collector.next_episode == 1
        rows = collector.collect(policy, 1)
        assert rows[0].terminated and not rows[0].truncated
        assert len(collector.episodes) == 1 and not engine.closed
        collector.collect(policy, 1)
        assert len(engine.requests) == 2 and collector.next_episode == 2
        assert engine.requests[-1]["reuse_completed_run"] is True
        assert collector.action_counts() == (4, 4) and collector.start_counts == (3, 3)
        assert collector.sessions[0].submitted_actions == 1
    finally:
        collector.close()
    assert engine.closed


def test_evaluation_reuses_per_lane_only(tmp_path: Path) -> None:
    engines: list[MemoryEngine] = []

    def factory() -> MemoryEngine:
        engine = MemoryEngine()
        engines.append(engine)
        return engine

    jobs = [("Ironclad", "one"), ("Silent", "two"), ("Defect", "three")]
    results = evaluate(actor(), factory, jobs, num_envs=1, max_actions=2,
                       per_floor=0.005, destination=tmp_path / "evaluation.json",
                       reuse_engine=True)
    assert [(result.character, result.seed) for result in results] == jobs
    assert len(engines) == 1 and len(engines[0].requests) == 3 and engines[0].closed
    assert all(result.actions == 1 and result.reward == pytest.approx(1.005)
               for result in results)


def test_config_reuse_is_explicit_and_preserves_legacy_signature() -> None:
    default = TrainConfig()
    assert default.reuse_engine is False and "reuse_engine" not in signature(default)
    enabled = config_from_dict({"reuse_engine": True})
    assert enabled.reuse_engine is True and signature(enabled)["reuse_engine"] is True
    assert {key: value for key, value in signature(enabled).items()
            if key != "reuse_engine"} == signature(default)
    assert signature(replace(enabled, reuse_engine=False)) == signature(default)


@pytest.mark.parametrize("value", [0, 1, "true", None])
def test_config_rejects_non_boolean_reuse(value: object) -> None:
    with pytest.raises(ValueError, match="reuse_engine must be bool"):
        config_from_dict({"reuse_engine": value})
