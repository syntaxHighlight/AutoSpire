"""One real game seam for training and evaluation; no hidden state enters the policy."""

import json
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Protocol

import torch

from autospire.game.actions import ActionSpace
from autospire.game.crystal_autoplay import (
    crystal_budget,
    inventory_delta,
    room_identity,
    visible_inventory,
)
from autospire.game.crystal_controller import (
    CONTROLLER_VERSION,
    choose_crystal_action,
    count_revealed,
    is_crystal_decision,
)
from autospire.game.observation import Observation, ObservationAdapter, ProtocolError
from autospire.game.wire import decision_response
from autospire.training.rl.actor import ActorCritic

CHARACTERS = ("Ironclad", "Silent", "Defect", "Regent", "Necrobinder")


class EpisodeActionLimit(ProtocolError):
    """The native-action budget ended, distinct from an invalid engine decision."""


class GameTransport(Protocol):
    def request(self, command: dict[str, Any]) -> dict[str, Any]: ...
    def submit(self, prefix: tuple[str, ...], *, revision: str) -> dict[str, Any]: ...
    def close(self) -> None: ...


EngineFactory = Callable[[], GameTransport]
ProgressCallback = Callable[[dict[str, Any]], None]


@dataclass
class ProgressReward:
    per_floor: float = 0.005
    position: tuple[int, int] = (0, 0)
    floors: int = 0
    awarded: float = 0.0
    ended: bool = False

    def begin(self, state: dict[str, Any]) -> None:
        self.position = self.read_position(state)

    @staticmethod
    def read_position(state: dict[str, Any]) -> tuple[int, int]:
        context = state["context"]
        act, floor = context["act"], context["floor"]
        if type(act) is not int or type(floor) is not int or act < 1 or floor < 0:
            raise ProtocolError("invalid game progress")
        return act, floor

    def advance(self, state: dict[str, Any]) -> float:
        if self.ended:
            raise ProtocolError("cannot reward an already terminated game")
        position = self.read_position(state)
        if position > self.position:
            increment = position[1] if position[0] > self.position[0] else (
                position[1] - self.position[1]
            )
            self.floors += increment
            self.position = position
        target = min(0.2, self.floors * self.per_floor)
        reward = target - self.awarded
        self.awarded = target
        if state["decision"] == "game_over":
            if type(state.get("victory")) is not bool:
                raise ProtocolError("terminal lacks victory flag")
            self.ended = True
            reward += float(state["victory"])
        return reward


@dataclass(frozen=True)
class EpisodeResult:
    character: str
    seed: str
    victory: bool
    floors: int
    act: int
    floor: int
    actions: int
    reward: float
    truncated: bool = False
    smith_cancellations: int = 0
    smith_reentry_blocks: int = 0
    crystal_sessions: int = 0
    crystal_actions: int = 0
    crystal_runs: list[dict[str, Any]] = field(default_factory=list)

    def progress_snapshot(self) -> dict[str, Any]:
        """Small, detached learning statistics suitable for live monitoring."""
        return {"character": self.character, "seed": self.seed, "victory": self.victory,
                "floors": self.floors, "act": self.act, "floor": self.floor,
                "actions": self.actions, "reward": self.reward, "truncated": self.truncated}


@dataclass(frozen=True)
class Transition:
    observation: Observation
    space: ActionSpace
    action: tuple[str, ...]
    log_prob: float
    value: float
    reward: float
    terminated: bool
    next_value: float
    truncated: bool = False


class GameSession:
    def __init__(
        self, factory: EngineFactory, *, per_floor: float = 0.005,
        max_actions: int = 10000, rest_site_guard: bool = False,
        crystal_controller: str = "disabled",
    ) -> None:
        if crystal_controller not in {"disabled", CONTROLLER_VERSION}:
            raise ValueError("unsupported crystal controller")
        self.factory = factory
        self.per_floor = per_floor
        self.max_actions = max_actions
        self.rest_site_guard = rest_site_guard
        self.crystal_controller = crystal_controller
        self.client: GameTransport | None = None
        self.state: dict[str, Any] | None = None
        self.adapter = ObservationAdapter(game_build="24724944", ascension=0)
        self.character = ""
        self.seed = ""
        self.actions: list[tuple[str, ...]] = []
        self.progress = ProgressReward(per_floor)
        self.total_reward = 0.0
        self.last_action: tuple[str, ...] | None = None
        self.submitted_actions = 0
        self.received_actions = 0
        self.smith_cancellations = 0
        self.smith_reentry_blocks = 0
        self._smith_origin: Any = None
        self._blocked_rest: Any = None
        self.crystal_sessions = 0
        self.crystal_actions = 0
        self.crystal_runs: list[dict[str, Any]] = []
        self._crystal_inventory: dict[str, Any] | None = None
        self._crystal_room: tuple[Any, ...] | None = None
        self._outcome: EpisodeResult | None = None

    def start(self, character: str, seed: str) -> None:
        self.close()
        self.character, self.seed = character, seed
        self.actions = []
        self.state = None
        self.last_action = None
        self.total_reward = 0.0
        self.progress = ProgressReward(self.per_floor)
        self.smith_cancellations = 0
        self.smith_reentry_blocks = 0
        self._smith_origin = None
        self._blocked_rest = None
        self.crystal_sessions = 0
        self.crystal_actions = 0
        self.crystal_runs = []
        self._crystal_inventory = None
        self._crystal_room = None
        self._outcome = None
        self.client = self.factory()
        self.state = decision_response(self.client.request({
            "cmd": "start_run", "character": character, "seed": seed, "ascension": 0,
        }))  # The pinned engine's default unlock profile is 'all'.
        self.progress.begin(self.state)
        try:
            self._drain_crystal()
        except EpisodeActionLimit:
            self.total_reward += self.progress.advance(self.state)
            raise
        self.adapter.encode(self.state)
        self.total_reward += self.progress.advance(self.state)
        if self.terminated:
            raise ProtocolError("game terminated at start_run")

    @property
    def terminated(self) -> bool:
        return self.state is not None and self.state["decision"] == "game_over"

    @property
    def active(self) -> bool:
        return (self.client is not None and self.state is not None
                and not self.terminated and self._outcome is None)

    def observation(self) -> Observation:
        """Encode the current decision without applying guards or consuming actions."""
        if not self.active:
            raise ProtocolError("no active game")
        assert self.state is not None
        return self.adapter.encode(self.state)

    def progress_snapshot(self) -> dict[str, Any]:
        act, floor = self.progress.position
        return {"character": self.character, "seed": self.seed, "act": act, "floor": floor,
                "floors": self.progress.floors, "actions": len(self.actions),
                "terminated": self.terminated, "active": self.active,
                "truncated": self._outcome is not None and self._outcome.truncated}

    def step(self, actor: ActorCritic, *, greedy: bool = False) -> Transition:
        observation, space = self.prepare()
        action, log_prob, value = actor.sample(observation, space, greedy=greedy)
        row = self.apply(observation, space, action, log_prob, value)
        with torch.no_grad():
            if not row.terminated:
                row = replace(row, next_value=float(actor.value(
                    actor.encode([self.observation()]))[0]))
        return row

    def prepare(self) -> tuple[Observation, ActionSpace]:
        if not self.active:
            raise ProtocolError("no active game")
        assert self.state is not None
        self._drain_crystal()
        if len(self.actions) >= self.max_actions:
            raise EpisodeActionLimit("episode action limit exceeded; not a normal death")
        space = ActionSpace.from_response(self.state)
        if self.rest_site_guard and self.state["decision"] == "rest_site":
            if self._blocked_rest != self._rest_signature(self.state):
                self._blocked_rest = None
            if self._blocked_rest is not None:
                commands = {tokens: command for tokens, command in space.commands.items()
                            if not self._is_smith(self.state, tokens)}
                if not commands:
                    raise ProtocolError("rest-site guard leaves no alternative to cancelled smith")
                space = replace(space, commands=commands)
        return self.adapter.encode(self.state), space

    @staticmethod
    def _is_smith(state: dict[str, Any], action: tuple[str, ...]) -> bool:
        return (state["decision"] == "rest_site" and len(action) == 2
                and action[0] == "choose_option"
                and any(choice["ref"] == action[1] and choice["kind"].upper() == "SMITH"
                        for choice in state["autospire"].get("choices", [])))

    @staticmethod
    def _rest_signature(state: dict[str, Any]) -> Any:
        # Compare visible game state, retaining inventory, progress and option effects.
        # Engine references and revision identify a response, not a changed game state.
        references: dict[str, str] = {}

        def identify(value: Any) -> None:
            if isinstance(value, dict):
                if isinstance(value.get("ref"), str):
                    references.setdefault(value["ref"], f"reference-{len(references)}")
                for key, item in sorted(value.items()):
                    if key not in {"revision", "legal_actions"}:
                        identify(item)
            elif isinstance(value, list):
                for item in value:
                    identify(item)

        def semantic(value: Any) -> Any:
            if isinstance(value, dict):
                return tuple((key, semantic(item)) for key, item in sorted(value.items())
                             if key not in {"ref", "revision", "legal_actions"})
            if isinstance(value, list):
                return tuple(semantic(item) for item in value)
            return references.get(value, value) if isinstance(value, str) else value

        identify(state)
        return semantic(state)

    def apply(
        self, observation: Observation, space: ActionSpace, action: tuple[str, ...],
        log_prob: float, value: float,
    ) -> Transition:
        assert self.client is not None
        assert self.state is not None
        # Validate against the sampled, possibly filtered space before touching the engine.
        original_space = ActionSpace.from_response(self.state)
        space.command(action, revision=original_space.revision)
        old_state = self.state
        smith = self._is_smith(old_state, action)
        blocked = (self.rest_site_guard and old_state["decision"] == "rest_site"
                   and self._blocked_rest == self._rest_signature(old_state)
                   and any(self._is_smith(old_state, tokens)
                           for tokens in original_space.commands)
                   and not any(self._is_smith(old_state, tokens) for tokens in space.commands))
        self._submit(action, revision=space.revision)
        self._update_crystal_result()
        try:
            self._drain_crystal()
        except EpisodeActionLimit:
            # A partial automatic sequence still made visible progress in this game.
            self.total_reward += self.progress.advance(self.state)
            raise
        self.adapter.encode(self.state)
        if blocked:
            self.smith_reentry_blocks += 1
        if smith:
            prompt = self.state["autospire"].get("prompt", {})
            self._smith_origin = (self._rest_signature(old_state)
                                  if self.state["decision"] == "card_select"
                                  and prompt.get("cancelable") is True else None)
        elif self._smith_origin is not None:
            if action == ("select_cards", "finish") and self.state["decision"] == "rest_site":
                self.smith_cancellations += 1
                if self.rest_site_guard and self._smith_origin == self._rest_signature(self.state):
                    self._blocked_rest = self._smith_origin
            self._smith_origin = None
        if not self.rest_site_guard or self.state["decision"] != "rest_site":
            self._blocked_rest = None
        reward = self.progress.advance(self.state)
        self.total_reward += reward
        return Transition(observation, space, action, log_prob, value, reward,
                          self.terminated, 0.0)

    def _submit(self, action: tuple[str, ...], *, revision: str) -> None:
        assert self.client is not None
        if len(self.actions) >= self.max_actions:
            raise EpisodeActionLimit("episode action limit exceeded during crystal sphere control")
        self.last_action = action
        self.submitted_actions += 1
        self.state = decision_response(self.client.submit(action, revision=revision))
        self.received_actions += 1
        self.actions.append(action)

    def _drain_crystal(self) -> None:
        assert self.state is not None
        if self.crystal_controller == "disabled" or not is_crystal_decision(self.state):
            return
        if self._crystal_inventory is not None:
            raise ProtocolError("crystal sphere reentered before previous rewards completed")
        self._crystal_inventory = visible_inventory(self.state)
        self._crystal_room = room_identity(self.state)
        budget = crystal_budget(self.state)
        run: dict[str, Any] = {
            "version": CONTROLLER_VERSION, "initial_budget": budget,
            "choices": [], "grid_complete": False, "complete": False,
        }
        self.crystal_runs.append(run)
        self.crystal_sessions += 1
        for remaining in range(budget, 0, -1):
            if crystal_budget(self.state) != remaining:
                raise ProtocolError("crystal sphere budget did not decrement by one")
            before = self.state
            action, trace = choose_crystal_action(before)
            trace.update(action=action, received=False, observed_new_cells=None)
            run["choices"].append(trace)  # Retain attempted command even if engine raises.
            space = ActionSpace.from_response(before)
            space.command(action, revision=space.revision)
            self._submit(action, revision=space.revision)
            self.crystal_actions += 1
            trace["received"] = True
            trace["observed_new_cells"] = count_revealed(before, self.state)
            self._update_crystal_result()
            if not is_crystal_decision(self.state):
                if remaining != 1:
                    raise ProtocolError("crystal sphere exited before budget exhausted")
                run["grid_complete"] = True
                return
        raise ProtocolError("crystal sphere failed to exit after budget exhausted")

    def _update_crystal_result(self) -> None:
        if self._crystal_inventory is None:
            return
        assert self.state is not None
        run = self.crystal_runs[-1]
        run["native_result"] = inventory_delta(self._crystal_inventory, self.state)
        if (self.state["decision"] in {"map_select", "game_over"}
                or room_identity(self.state) != self._crystal_room):
            run["complete"] = True
            self._crystal_inventory = None
            self._crystal_room = None

    def result(self) -> EpisodeResult:
        if self._outcome is not None:
            return deepcopy(self._outcome)
        if not self.terminated or self.state is None:
            raise ProtocolError("unfinished game is not an episode result")
        return self._result(truncated=False)

    def _result(self, *, truncated: bool) -> EpisodeResult:
        assert self.state is not None
        act, floor = self.progress.position
        return EpisodeResult(self.character, self.seed,
                             bool(self.state["victory"]) if not truncated else False,
                             self.progress.floors, act, floor, len(self.actions), self.total_reward,
                             truncated=truncated,
                             smith_cancellations=self.smith_cancellations,
                             smith_reentry_blocks=self.smith_reentry_blocks,
                             crystal_sessions=self.crystal_sessions,
                             crystal_actions=self.crystal_actions,
                             crystal_runs=deepcopy(self.crystal_runs))

    def finish(self, *, truncate_at_limit: bool = False) -> EpisodeResult | None:
        """Finish a terminal game, or explicitly accept the evaluation action budget."""
        if self._outcome is not None:
            return self.result()
        if self.state is None:
            return None
        truncated = not self.terminated
        if truncated and not (truncate_at_limit and len(self.actions) >= self.max_actions):
            return None
        self._outcome = self._result(truncated=truncated)
        self.close()
        return self.result()

    def diagnostic(self) -> dict[str, Any]:
        # Bounded by max_actions; only the last response, not a full observation trace.
        return {"character": self.character, "seed": self.seed, "ascension": 0,
                "actions": self.actions, "last_attempted_action": self.last_action,
                "smith_cancellations": self.smith_cancellations,
                "smith_reentry_blocks": self.smith_reentry_blocks,
                "crystal_sessions": self.crystal_sessions,
                "crystal_actions": self.crystal_actions,
                "crystal_runs": deepcopy(self.crystal_runs),
                "last_response": self.state}

    def close(self) -> None:
        if self.client is not None:
            self.client.close()
            self.client = None


@dataclass
class RolloutCollector:
    session: GameSession
    seed: int
    next_episode: int = 0
    episodes: list[EpisodeResult] = field(default_factory=list)
    pending: list[Transition] = field(default_factory=list)

    def progress_snapshot(self) -> dict[str, Any]:
        return {"actions": len(self.pending), "completed_games": len(self.episodes),
                "sessions": [self.session.progress_snapshot()],
                "episodes": [row.progress_snapshot() for row in self.episodes]}

    def collect(self, actor: ActorCritic, count: int, *,
                progress_callback: ProgressCallback | None = None) -> list[Transition]:
        if count < 1:
            raise ValueError("rollout size must be positive")
        self.pending = []
        self.episodes = []
        for _ in range(count):
            if not self.session.active:
                index = self.next_episode
                self.next_episode += 1  # Never reuse a seed after failed/abandoned initialization.
                self.session.start(CHARACTERS[index % len(CHARACTERS)],
                                   f"rl-train-{self.seed}-{index}")
                if progress_callback is not None:
                    progress_callback({**self.progress_snapshot(), "total_actions": count})
            self.pending.append(self.session.step(actor))
            result = self.session.finish()
            if result is not None:
                self.episodes.append(result)
            if progress_callback is not None:
                progress_callback({**self.progress_snapshot(), "total_actions": count})
        return self.pending


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


class ParallelCollector:
    """Concurrent engine I/O, batched model inference; flatten only within each lane."""

    def __init__(self, factory: EngineFactory, *, num_envs: int, seed: int,
                 per_floor: float = 0.005, max_actions: int = 10000,
                 rest_site_guard: bool = False, crystal_controller: str = "disabled") -> None:
        if num_envs < 1:
            raise ValueError("num_envs must be positive")
        self.sessions = [GameSession(factory, per_floor=per_floor, max_actions=max_actions,
                                     rest_site_guard=rest_site_guard,
                                     crystal_controller=crystal_controller)
                         for _ in range(num_envs)]
        self.pool = ThreadPoolExecutor(max_workers=num_envs, thread_name_prefix="rl-engine")
        self.seed = seed
        self.next_episode = 0
        self.episodes: list[EpisodeResult] = []
        self.pending: list[Transition] = []
        self.timings: dict[str, float] = {}
        self.start_counts = (0, 0)

    def action_counts(self) -> tuple[int, int]:
        return (sum(s.submitted_actions for s in self.sessions),
                sum(s.received_actions for s in self.sessions))

    def progress_snapshot(self) -> dict[str, Any]:
        return {"actions": len(self.pending), "completed_games": len(self.episodes),
                "sessions": [session.progress_snapshot() for session in self.sessions],
                "episodes": [row.progress_snapshot() for row in self.episodes]}

    def collect(self, actor: ActorCritic, count: int, *,
                progress_callback: ProgressCallback | None = None) -> list[Transition]:
        if count < len(self.sessions):
            raise ValueError("rollout_size must be at least num_envs")
        self.pending = []
        self.episodes = []
        self.start_counts = self.action_counts()
        self.timings = {"engine_seconds": 0.0, "inference_seconds": 0.0}
        lanes: list[list[Transition]] = [[] for _ in self.sessions]
        remaining = count
        while remaining:
            size = min(remaining, len(self.sessions))
            active = self.sessions[:size]
            started = time.monotonic()
            futures = []
            for session in active:
                if not session.active:
                    index = self.next_episode
                    self.next_episode += 1
                    futures.append(self.pool.submit(
                        session.start, CHARACTERS[index % len(CHARACTERS)],
                        f"rl-train-{self.seed}-{index}",
                    ))
            self._finish(futures)
            self.timings["engine_seconds"] += time.monotonic() - started
            if futures and progress_callback is not None:
                progress_callback({**self.progress_snapshot(), "total_actions": count})
            prepared = [session.prepare() for session in active]
            started = time.monotonic()
            choices = actor.sample_many([p[0] for p in prepared], [p[1] for p in prepared])
            self.timings["inference_seconds"] += time.monotonic() - started
            started = time.monotonic()
            jobs = [self.pool.submit(session.apply, pair[0], pair[1],
                                     choice[0], choice[1], choice[2])
                    for session, pair, choice in zip(active, prepared, choices, strict=True)]
            self._finish(jobs)
            rows = [job.result() for job in jobs]
            self.timings["engine_seconds"] += time.monotonic() - started
            for lane, row in zip(lanes, rows):
                lane.append(row)
            self.pending.extend(rows)
            for session in active:
                result = session.finish()
                if result is not None:
                    self.episodes.append(result)
            remaining -= size
            if progress_callback is not None:
                progress_callback({**self.progress_snapshot(), "total_actions": count})
        # Reuse the next sampled value inside each lane; only its tail needs a forward pass.
        tails = [i for i, lane in enumerate(lanes) if not lane[-1].terminated]
        if tails:
            started = time.monotonic()
            observations = [self.sessions[i].observation() for i in tails]
            with torch.no_grad():
                values = actor.value(actor.encode(observations)).tolist()
            for i, value in zip(tails, values, strict=True):
                lanes[i][-1] = replace(lanes[i][-1], next_value=value, truncated=True)
            self.timings["inference_seconds"] += time.monotonic() - started
        for lane in lanes:
            for i in range(len(lane) - 1):
                if not lane[i].terminated:
                    lane[i] = replace(lane[i], next_value=lane[i + 1].value)
        self.pending = [row for lane in lanes for row in lane]
        return self.pending

    @staticmethod
    def _finish(futures: Any) -> None:
        # Wait for every submitted operation even when one fails, then report the first error.
        errors = []
        for future in futures:
            try:
                future.result()
            except Exception as error:
                errors.append(error)
        if errors:
            raise errors[0]

    def diagnostic(self) -> list[dict[str, Any]]:
        return [session.diagnostic() for session in self.sessions]

    def close(self) -> None:
        self.pool.shutdown(wait=True)
        for session in self.sessions:
            session.close()
