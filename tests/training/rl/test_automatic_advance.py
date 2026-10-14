"""Policy collection counts native confirmations without sampling them."""

import json
from collections.abc import Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from autospire.game.actions import ActionSpace
from autospire.game.automatic import AUTOMATIC_POLICY_VERSION, automatic_command
from autospire.game.observation import Observation, ProtocolError
from autospire.training.rl.config import TrainConfig, config_from_dict, signature
from autospire.training.rl.evaluation import evaluate
from autospire.training.rl.rollout import (
    EpisodeActionLimit,
    GameSession,
    ParallelCollector,
    RolloutCollector,
    Transition,
)
from tests.training.rl.test_engine_reuse import actor, states


def boundary(name: str, *, floor: int = 0, act: int = 1,
             terminal: bool = False, proceed: bool = False) -> dict[str, Any]:
    result = deepcopy(states()[int(terminal)])
    result["context"].update(act=act, floor=floor)
    result["autospire"]["revision"] = name
    if terminal:
        result["victory"] = True
    if proceed:
        result["decision"] = "event_choice"
        result["context"]["room_type"] = "Event"
        result["autospire"].update(
            map=[], choices=[dict(ref="confirm", index=0, kind="PROCEED",
                action="choose_option", argument="option_index", enabled=True,
                context="event", card=None, stats={})],
            legal_actions=[dict(tokens=["choose_option", "confirm"], command=dict(
                cmd="action", action="choose_option", args=dict(option_index=0)))],
        )
    return result


def crystal_boundary() -> dict[str, Any]:
    result = boundary("crystal", floor=1)
    result["decision"] = "event_choice"
    result["context"]["room_type"] = "Event"
    choices: list[dict[str, Any]] = []
    commands: list[dict[str, Any]] = []
    for y in range(11):
        for x in range(11):
            for tool in ("small", "big"):
                ref, index = f"cell-{x}-{y}-{tool}", 2 * (11 * y + x) + int(tool == "big")
                choices.append(dict(ref=ref, index=index, kind=f"crystal_sphere_{tool}",
                    context="EVENT.CRYSTAL_SPHERE:minigame", enabled=True,
                    action="choose_option", argument="option_index", stats=dict(
                        grid_x=str(x), grid_y=str(y), grid_width="11", grid_height="11",
                        divinations_remaining="1", hidden="1")))
                commands.append(dict(tokens=["choose_option", ref], command=dict(
                    cmd="action", action="choose_option", args=dict(option_index=index))))
    result["autospire"].update(choices=choices, legal_actions=commands, map=[])
    return result


def unique_map(name: str, *, floor: int = 0) -> dict[str, Any]:
    result = boundary(name, floor=floor)
    result["autospire"]["legal_actions"] = result["autospire"]["legal_actions"][:1]
    return result


def resolved_rewards(name: str, *, floor: int = 0) -> dict[str, Any]:
    result = boundary(name, floor=floor)
    result["decision"] = "reward_screen"
    result["autospire"].update(map=[], rewards=[], legal_actions=[dict(
        tokens=["leave_rewards"], command=dict(cmd="action", action="leave_rewards", args={}))])
    return result


class AdvanceEngine:
    def __init__(self, frames: list[dict[str, Any]], *, stop: str | None = None,
                 completed: bool = True, stop_after: str | None = None) -> None:
        self.frames = deepcopy(frames)
        self.index = 0
        self.closed = False
        self.stop, self.completed = stop, completed
        self.stop_after = stop_after
        self.commands: list[dict[str, Any]] = []
        self.policy_actions: list[tuple[str, ...]] = []

    @property
    def current(self) -> dict[str, Any]:
        return self.frames[self.index]

    def request(self, command: dict[str, Any]) -> dict[str, Any]:
        assert not self.closed
        self.commands.append(deepcopy(command))
        if command["cmd"] == "start_run":
            self.index = 0
            return deepcopy(self.current)
        assert command["cmd"] == "advance"
        assert command["version"] == AUTOMATIC_POLICY_VERSION
        assert command["revision"] == self.current["autospire"]["revision"]
        steps = []
        if self.stop is None:
            for _ in range(command["max_steps"]):
                wire = automatic_command(self.current)
                if wire is None:
                    break
                before = deepcopy(self.current)
                self.index += 1
                steps.append(dict(command=wire, before=before, after=deepcopy(self.current),
                                  executed=True, completed=self.completed))
                if not self.completed:
                    break
        stop = (self.stop or self.stop_after or ("pending" if not self.completed else
                             "terminal" if self.current["decision"] == "game_over" else
                             "budget" if automatic_command(self.current) is not None else
                             "external"))
        return dict(deepcopy(self.current), automatic=dict(version=1, steps=steps, stop=stop))

    def submit(self, prefix: tuple[str, ...], *, revision: str) -> dict[str, Any]:
        assert not self.closed
        ActionSpace.from_response(self.current).command(prefix, revision=revision)
        self.policy_actions.append(prefix)
        self.index += 1
        return deepcopy(self.current)

    def close(self) -> None:
        self.closed = True


def apply_first(session: GameSession) -> Transition:
    observation, space = session.prepare()
    prefix: tuple[str, ...] = ()
    while options := space.options(prefix):
        prefix += (options[0],)
    return session.apply(observation, space, prefix, -0.1, 0.2)


@pytest.mark.parametrize("extra", ["option", "discard_potion", "use_potion"])
def test_complete_legal_set_stays_with_policy(extra: str) -> None:
    initial = boundary("before", proceed=True)
    extension = initial["autospire"]
    if extra == "option":
        extension["choices"].append(dict(extension["choices"][0], ref="other", index=1))
        extension["legal_actions"].append(dict(tokens=["choose_option", "other"],
            command=dict(cmd="action", action="choose_option", args=dict(option_index=1))))
    else:
        extension["potions"] = [dict(ref="potion", index=0, kind="POTION.TEST", usable=True,
                                      target_type="None", usage="AnyTime", stats={})]
        extension["legal_actions"].append(dict(tokens=[extra, "potion"],
            command=dict(cmd="action", action=extra, args=dict(potion_index=0))))
    engine = AdvanceEngine([initial])
    session = GameSession(lambda: engine)
    session.start("Ironclad", "several")
    assert automatic_command(session.state or {}) is None
    assert len(session.prepare()[1].commands) == 2
    assert len(engine.commands) == 1 and session.automatic_actions == 0
    session.close()


def test_start_confirmation_skips_encode_and_preserves_reward_hook(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = AdvanceEngine([boundary("before", proceed=True), boundary("ready", floor=1),
                            boundary("end", floor=2, terminal=True)])
    session = GameSession(lambda: engine)
    encoded: list[str] = []
    original = session.adapter.encode

    def encode(raw: dict[str, Any]) -> Observation:
        encoded.append(raw["decision"])
        assert raw["decision"] != "event_choice"
        return original(raw)

    monkeypatch.setattr(session.adapter, "encode", encode)
    session.start("Ironclad", "start")
    assert session.total_reward == pytest.approx(0.005)
    assert session.automatic_actions == session.received_actions == 1
    row = apply_first(session)
    assert row.terminated and row.reward == pytest.approx(1.01)
    result = session.finish()
    assert result is not None and result.reward == pytest.approx(row.reward)
    assert result.actions == 2 and result.automatic_actions == result.external_actions == 1
    assert result.action_tokens == 4 and result.automatic_completed == 1
    assert engine.policy_actions == [row.action]
    assert encoded == ["map_select", "map_select", "game_over", "game_over"]


def test_after_policy_automatic_terminal_rewards_last_external_transition() -> None:
    engine = AdvanceEngine([boundary("ready"), boundary("confirm", floor=1, proceed=True),
                            boundary("end", floor=2, terminal=True)])
    session = GameSession(lambda: engine)
    session.start("Silent", "terminal")
    row = apply_first(session)
    assert row.terminated and row.reward == pytest.approx(1.01)
    assert row.complete_actions == 2 and row.automatic_actions == 1
    assert row.action_tokens == 4
    assert session.finish() is not None
    assert len(engine.policy_actions) == 1


def test_cross_act_automatic_chain_does_not_drop_floor_rewards() -> None:
    engine = AdvanceEngine([boundary("one", proceed=True),
                            boundary("two", floor=20, proceed=True),
                            boundary("map", act=2),
                            boundary("end", act=2, floor=1, terminal=True)])
    session = GameSession(lambda: engine)
    session.start("Silent", "acts")
    assert session.progress.floors == 20 and session.total_reward == pytest.approx(0.1)
    row = apply_first(session)
    assert row.reward == pytest.approx(1.105) and session.total_reward == pytest.approx(1.105)
    assert session.progress.floors == 21
    session.finish()


def test_unique_map_resolved_rewards_and_proceed_share_policy_boundary() -> None:
    engine = AdvanceEngine([unique_map("only-map"), resolved_rewards("rewards", floor=1),
                            boundary("confirm", floor=2, proceed=True),
                            boundary("external", floor=3),
                            boundary("end", floor=4, terminal=True)])
    session = GameSession(lambda: engine)
    session.start("Defect", "shared")
    assert session.state is not None and session.state["autospire"]["revision"] == "external"
    assert session.automatic_actions == 3 and not engine.policy_actions
    assert [action[0] for action in session.actions] == [
        "select_map_node", "leave_rewards", "choose_option"]
    assert session.action_tokens == 5 and session.total_reward == pytest.approx(0.015)
    row = apply_first(session)
    assert row.terminated and row.reward == pytest.approx(1.02)
    result = session.finish()
    assert result is not None and result.external_actions == 1 and result.action_tokens == 7


@pytest.mark.parametrize("phase", ["map", "rewards"])
def test_potion_blocks_unique_flow_in_every_shared_phase(phase: str) -> None:
    initial = unique_map("map") if phase == "map" else resolved_rewards("rewards")
    extension = initial["autospire"]
    extension["potions"] = [dict(ref="potion", index=0, kind="POTION.TEST",
                                  usage="AnyTime", target_type="None")]
    extension["legal_actions"].append(dict(tokens=["discard_potion", "potion"],
        command=dict(cmd="action", action="discard_potion", args=dict(potion_index=0))))
    engine = AdvanceEngine([initial])
    session = GameSession(lambda: engine)
    session.start("Regent", "potion")
    assert len(session.prepare()[1].commands) == 2 and session.automatic_actions == 0
    assert len(engine.commands) == 1
    session.close()


def test_unconsumed_disabled_reward_keeps_sole_leave_external() -> None:
    root = Path(__file__).parents[2] / "fixtures/protocol"
    original: dict[str, Any] = json.loads((root / "reward-screen.json").read_text())["steps"][0][
        "before"]
    reward = next(reward for reward in original["autospire"]["rewards"]
                  if reward["kind"] == "gold")
    initial = resolved_rewards("unconsumed")
    initial["autospire"]["rewards"] = [dict(reward, enabled=False)]
    engine = AdvanceEngine([initial])
    session = GameSession(lambda: engine)
    session.start("Ironclad", "disabled")
    assert list(session.prepare()[1].commands) == [("leave_rewards",)]
    assert len(engine.commands) == 1 and session.automatic_actions == 0
    session.close()


def test_native_pending_child_is_counted_once_then_exposed_to_policy() -> None:
    root = Path(__file__).parents[2] / "fixtures/protocol"
    selection: dict[str, Any] = json.loads((root / "card-selection.json").read_text())["before"]
    selection["autospire"]["revision"] = "child"
    engine = AdvanceEngine([boundary("before", proceed=True), selection,
                            boundary("end", floor=2, terminal=True)], completed=False)
    session = GameSession(lambda: engine, reuse_engine=True)
    session.start("Ironclad", "nested")
    assert session.state is not None and session.state["decision"] == "card_select"
    assert session.automatic_incomplete == 1 and session.automatic_completed == 0
    assert session.submitted_actions == session.received_actions == len(session.actions) == 1
    session.prepare()
    assert len(engine.commands) == 2
    row = apply_first(session)
    assert row.terminated and session.finish() is not None
    assert session.client is engine and not engine.closed
    session.close()


@pytest.mark.parametrize("reuse", [False, True])
@pytest.mark.parametrize("at_start", [False, True])
def test_pending_terminal_retires_and_cannot_become_healthy_result(
    reuse: bool, at_start: bool,
) -> None:
    frames = [boundary("proceed", floor=1, proceed=True),
              boundary("end", floor=2, terminal=True)]
    if not at_start:
        frames.insert(0, boundary("ready"))
    engine = AdvanceEngine(frames, completed=False)
    session = GameSession(lambda: engine, reuse_engine=reuse)
    if at_start:
        with pytest.raises(ProtocolError, match="terminal operation is incomplete"):
            session.start("Regent", "incomplete-terminal")
    else:
        session.start("Regent", "incomplete-terminal")
        with pytest.raises(ProtocolError, match="terminal operation is incomplete"):
            apply_first(session)
    assert engine.closed and session.client is None and not session.active
    assert session.automatic_actions == session.automatic_incomplete == 1
    expected_actions = 1 if at_start else 2
    assert session.received_actions == session.submitted_actions == len(session.actions)
    assert len(session.actions) == expected_actions
    expected_reward = 1.005 if at_start else 1.01
    assert session.total_reward == pytest.approx(expected_reward)
    assert session.diagnostic()["automatic_terminal_incomplete"] is True
    with pytest.raises(ProtocolError, match="terminal operation is incomplete"):
        session.finish()
    with pytest.raises(ProtocolError, match="terminal operation is incomplete"):
        session.finish(truncate_at_limit=True)
    with pytest.raises(ProtocolError, match="terminal operation is incomplete"):
        session.result()
    assert session.client is None


@pytest.mark.parametrize("stop", ["no_progress", "pending"])
def test_stalled_confirmation_retires_without_policy_or_loop(stop: str) -> None:
    engine = AdvanceEngine([boundary("before", proceed=True)], stop=stop)
    session = GameSession(lambda: engine, reuse_engine=True)
    with pytest.raises(ProtocolError, match="no progress|no external selection"):
        session.start("Ironclad", "stalled")
    assert engine.closed and not engine.policy_actions
    assert len(engine.commands) == 2 and session.received_actions == 0


def test_no_progress_after_execution_still_counts_real_action() -> None:
    engine = AdvanceEngine([boundary("before", proceed=True),
                            boundary("after", floor=1)], stop_after="no_progress")
    session = GameSession(lambda: engine)
    with pytest.raises(ProtocolError, match="no progress"):
        session.start("Silent", "executed-stall")
    assert session.received_actions == session.submitted_actions == len(session.actions) == 1
    assert session.automatic_actions == 1 and session.total_reward == pytest.approx(0.005)
    assert engine.closed and not engine.policy_actions


def test_empty_boundary_stops_before_policy_inference() -> None:
    empty = boundary("empty")
    empty["autospire"]["legal_actions"] = []
    engine = AdvanceEngine([boundary("before", proceed=True), empty])
    session = GameSession(lambda: engine)
    session.start("Ironclad", "empty")
    with pytest.raises(ProtocolError, match="empty legal action set"):
        session.prepare()
    assert session.automatic_actions == 1 and not engine.policy_actions
    assert len(engine.commands) == 2
    session.close()


def test_remaining_game_budget_bounds_advance_and_truncation() -> None:
    engine = AdvanceEngine([boundary("one", proceed=True),
                            boundary("two", floor=1, proceed=True),
                            boundary("three", floor=2, proceed=True)])
    session = GameSession(lambda: engine, max_actions=2, reuse_engine=True)
    with pytest.raises(EpisodeActionLimit, match="automatic advance"):
        session.start("Ironclad", "limited")
    assert engine.commands[-1]["max_steps"] == 2
    assert session.received_actions == session.submitted_actions == 2
    assert session.automatic_actions == len(session.actions) == 2
    result = session.finish(truncate_at_limit=True)
    assert result is not None and result.truncated and result.reward == pytest.approx(0.01)
    assert engine.closed


def test_automatic_budget_chunks_are_finite_and_terminal_can_reuse() -> None:
    engine = AdvanceEngine([*[boundary(f"step-{i}", floor=i, proceed=True) for i in range(40)],
                            boundary("end", floor=40, terminal=True)])
    session = GameSession(lambda: engine, reuse_engine=True)
    session.start("Defect", "long")
    assert [command["max_steps"] for command in engine.commands[1:]] == [32, 32]
    result = session.finish()
    assert result is not None and result.actions == result.automatic_actions == 40
    assert result.external_actions == 0 and result.reward == pytest.approx(1.2)
    session.start("Regent", "next")
    assert engine.commands[3]["reuse_completed_run"] is True
    assert session.received_actions == 40 and session.total_received_actions == 80
    assert not engine.closed
    session.close()


def test_collector_counts_actual_actions_and_reports_overshoot() -> None:
    engine = AdvanceEngine([boundary("ready"), boundary("one", floor=1, proceed=True),
                            boundary("two", floor=2, proceed=True), boundary("map", floor=3),
                            boundary("end", floor=4, terminal=True)])
    collector = ParallelCollector(lambda: engine, num_envs=1, seed=4)
    try:
        rows = collector.collect(actor(), 1)
        assert len(rows) == 1 and rows[0].truncated and not rows[0].terminated
        assert rows[0].reward == pytest.approx(0.015)
        assert collector.collected_actions == 3 and collector.overshoot == 2
        assert collector.collected_automatic_actions == 2
        assert collector.collected_action_tokens == 6
        assert collector.progress_snapshot()["actions"] == 3
        assert collector.progress_snapshot()["policy_transitions"] == 1
        rows = collector.collect(actor(), 1)
        assert len(rows) == 1 and rows[0].terminated and rows[0].reward == pytest.approx(1.005)
        assert collector.collected_actions == 1 and collector.overshoot == 0
        assert collector.episodes[0].actions == 4
        assert len(engine.commands) == 2 and len(engine.policy_actions) == 2
    finally:
        collector.close()


def test_controller_native_confirmations_and_policy_have_distinct_counts() -> None:
    engine = AdvanceEngine([boundary("ready"), crystal_boundary(),
                            boundary("proceed", floor=1, proceed=True),
                            boundary("map", floor=2)])
    collector = ParallelCollector(lambda: engine, num_envs=1, seed=4,
                                  crystal_controller="visible-v1")
    try:
        rows = collector.collect(actor(), 1)
        assert len(rows) == 1 and rows[0].truncated
        assert rows[0].complete_actions == 3
        assert rows[0].controller_actions == rows[0].automatic_actions == 1
        assert collector.collected_controller_actions == collector.collected_automatic_actions == 1
        assert collector.collected_actions == 3 and collector.overshoot == 2
        session = collector.sessions[0]
        assert session.external_actions == session.crystal_actions == session.controller_actions == 1
        assert session.automatic_actions == 1 and session.action_tokens == 6
        assert rows[0].reward == session.total_reward == pytest.approx(0.01)
    finally:
        collector.close()


def test_automatic_only_lane_does_not_reassign_other_lanes_bootstrap() -> None:
    engines = [AdvanceEngine([boundary("automatic", proceed=True),
                              boundary("end", floor=1, terminal=True)]),
               AdvanceEngine([boundary("ready"), boundary("tail", floor=1)])]
    unused = list(engines)
    collector = ParallelCollector(lambda: unused.pop(0), num_envs=2, seed=5)
    try:
        rows = collector.collect(actor(), 2)
        assert len(rows) == 1 and rows[0].truncated and not rows[0].terminated
        assert collector.collected_actions == 2 and collector.collected_automatic_actions == 1
        assert collector.episodes[0].actions == 1 and collector.next_episode == 2
        assert not collector.sessions[0].active and collector.sessions[1].active
        assert collector.sessions[1].state is not None
        assert collector.sessions[1].state["autospire"]["revision"] == "tail"
        assert rows[0].reward == pytest.approx(0.005)
    finally:
        collector.close()


@pytest.mark.parametrize("parallel", [True, False])
def test_initial_automatic_terminal_has_episode_but_no_policy_sample(
    parallel: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = AdvanceEngine([boundary("before", proceed=True),
                            boundary("end", floor=1, terminal=True)])
    policy = actor()

    def sample_many(observations: Sequence[Observation], spaces: Sequence[ActionSpace],
                    *, greedy: bool = False) -> list[tuple[tuple[str, ...], float, float]]:
        pytest.fail("automatic-only game reached policy inference")

    monkeypatch.setattr(policy, "sample_many", sample_many)
    if parallel:
        collector = ParallelCollector(lambda: engine, num_envs=1, seed=3)
        try:
            assert collector.collect(policy, 1) == []
            assert collector.collected_actions == 1
            assert collector.episodes[0].reward == pytest.approx(1.005)
        finally:
            collector.close()
    else:
        session = GameSession(lambda: engine)
        single = RolloutCollector(session, seed=3)
        assert single.collect(policy, 1) == []
        assert single.collected_actions == 1 and single.episodes[0].actions == 1
        session.close()


def test_evaluation_records_automatic_only_game_without_inference(tmp_path: Path) -> None:
    engine = AdvanceEngine([boundary("before", proceed=True),
                            boundary("end", floor=1, terminal=True)])
    rows = evaluate(actor(), lambda: engine, [("Defect", "automatic")], num_envs=1,
                    max_actions=2, per_floor=0.005, destination=tmp_path / "result.json")
    assert rows[0].automatic_actions == rows[0].actions == 1 and rows[0].external_actions == 0
    assert engine.closed


def test_config_signature_versions_automatic_policy() -> None:
    config = config_from_dict({})
    assert config.automatic_policy_version == AUTOMATIC_POLICY_VERSION
    assert signature(config)["automatic_policy_version"] == AUTOMATIC_POLICY_VERSION
    legacy = {key: value for key, value in signature(config).items()
              if key != "automatic_policy_version"}
    assert legacy != signature(TrainConfig())


@pytest.mark.parametrize("version", [0, 2, True, "1"])
def test_config_rejects_unknown_automatic_policy(version: object) -> None:
    with pytest.raises(ValueError, match="automatic_policy_version"):
        config_from_dict({"automatic_policy_version": version})
