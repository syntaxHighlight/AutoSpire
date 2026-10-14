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
from autospire.game.automatic import (
    AUTOMATIC_POLICY_VERSION,
    MAX_AUTOMATIC_STEPS,
    advance,
    automatic_command,
)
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
    external_actions: int = 0
    automatic_actions: int = 0
    controller_actions: int = 0
    action_tokens: int = 0
    automatic_completed: int = 0
    automatic_incomplete: int = 0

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
    complete_actions: int = 1
    automatic_actions: int = 0
    controller_actions: int = 0
    action_tokens: int = 0


class GameSession:
    def __init__(
        self, factory: EngineFactory, *, per_floor: float = 0.005,
        max_actions: int = 10000, rest_site_guard: bool = False,
        crystal_controller: str = "disabled",
        reuse_engine: bool = False,
        automatic_policy_version: int = AUTOMATIC_POLICY_VERSION,
    ) -> None:
        if crystal_controller not in {"disabled", CONTROLLER_VERSION}:
            raise ValueError("unsupported crystal controller")
        if type(reuse_engine) is not bool:
            raise ValueError("reuse_engine must be bool")
        if (type(automatic_policy_version) is not int
                or automatic_policy_version != AUTOMATIC_POLICY_VERSION):
            raise ValueError("unsupported automatic_policy_version")
        self.factory = factory
        self.per_floor = per_floor
        self.max_actions = max_actions
        self.rest_site_guard = rest_site_guard
        self.crystal_controller = crystal_controller
        self.reuse_engine = reuse_engine
        self.automatic_policy_version = automatic_policy_version
        self._reuse_ready = False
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
        self.total_submitted_actions = 0
        self.total_received_actions = 0
        self.total_external_actions = 0
        self.total_automatic_actions = 0
        self.total_controller_actions = 0
        self.total_action_tokens = 0
        self.external_actions = 0
        self.automatic_actions = 0
        self.controller_actions = 0
        self.action_tokens = 0
        self.automatic_completed = 0
        self.automatic_incomplete = 0
        self.automatic_runs: list[dict[str, Any]] = []
        self._automatic_terminal_incomplete = False
        self._pending_reward = 0.0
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
        try:
            self._start(character, seed)
        except BaseException:
            self.close()
            raise

    def _start(self, character: str, seed: str) -> None:
        reuse = self.reuse_engine and self._reuse_ready and self.client is not None
        if not reuse:
            self.close()
        self._reuse_ready = False
        self.character, self.seed = character, seed
        self.actions = []
        self.state = None
        self.last_action = None
        self.submitted_actions = 0
        self.received_actions = 0
        self.external_actions = 0
        self.automatic_actions = 0
        self.controller_actions = 0
        self.action_tokens = 0
        self.automatic_completed = 0
        self.automatic_incomplete = 0
        self.automatic_runs = []
        self._automatic_terminal_incomplete = False
        self._pending_reward = 0.0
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
        if self.client is None:
            self.client = self.factory()
        command: dict[str, Any] = {
            "cmd": "start_run", "character": character, "seed": seed, "ascension": 0,
        }
        if reuse:
            command["reuse_completed_run"] = True
        self.state = decision_response(self.client.request(command))
        # The pinned engine's default unlock profile is 'all'.
        self.progress.begin(self.state)
        try:
            self._drain_automatic()
        except EpisodeActionLimit:
            self._record_progress()
            raise
        self.adapter.encode(self.state)
        self._record_progress()
        if self.terminated and not (self.automatic_actions or self.controller_actions):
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
                "external_actions": self.external_actions,
                "automatic_actions": self.automatic_actions,
                "controller_actions": self.controller_actions,
                "action_tokens": self.action_tokens,
                "terminated": self.terminated, "active": self.active,
                "truncated": self._outcome is not None and self._outcome.truncated}

    def step(self, actor: ActorCritic, *, greedy: bool = False) -> Transition:
        try:
            observation, space = self.prepare()
            action, log_prob, value = actor.sample(observation, space, greedy=greedy)
            row = self.apply(observation, space, action, log_prob, value)
            with torch.no_grad():
                if not row.terminated:
                    row = replace(row, next_value=float(actor.value(
                        actor.encode([self.observation()]))[0]))
            return row
        except BaseException:
            if self.reuse_engine:
                self.close()
            raise

    def prepare(self) -> tuple[Observation, ActionSpace]:
        try:
            return self._prepare()
        except BaseException:
            if self.reuse_engine:
                self.close()
            raise

    def _prepare(self) -> tuple[Observation, ActionSpace]:
        if not self.active:
            raise ProtocolError("no active game")
        assert self.state is not None
        self._drain_automatic()
        self._record_progress()
        if self.terminated:
            raise ProtocolError("game terminated during automatic preparation")
        if len(self.actions) >= self.max_actions:
            raise EpisodeActionLimit("episode action limit exceeded; not a normal death")
        space = ActionSpace.from_response(self.state)
        if not space.commands and space.selection is None:
            raise ProtocolError("empty legal action set at policy boundary")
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
        try:
            return self._apply(observation, space, action, log_prob, value)
        except BaseException:
            if self.reuse_engine:
                self.close()
            raise

    def _apply(
        self, observation: Observation, space: ActionSpace, action: tuple[str, ...],
        log_prob: float, value: float,
    ) -> Transition:
        assert self.client is not None
        assert self.state is not None
        # Validate against the sampled, possibly filtered space before touching the engine.
        original_space = ActionSpace.from_response(self.state)
        space.command(action, revision=original_space.revision)
        old_state = self.state
        before_actions = len(self.actions)
        before_automatic = self.automatic_actions
        before_controller = self.controller_actions
        before_tokens = self.action_tokens
        smith = self._is_smith(old_state, action)
        blocked = (self.rest_site_guard and old_state["decision"] == "rest_site"
                   and self._blocked_rest == self._rest_signature(old_state)
                   and any(self._is_smith(old_state, tokens)
                           for tokens in original_space.commands)
                   and not any(self._is_smith(old_state, tokens) for tokens in space.commands))
        self._submit(action, revision=space.revision)
        self._update_crystal_result()
        try:
            self._drain_automatic()
        except EpisodeActionLimit:
            # A partial automatic sequence still made visible progress in this game.
            self._record_progress()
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
        self._record_progress()
        reward, self._pending_reward = self._pending_reward, 0.0
        return Transition(observation, space, action, log_prob, value, reward,
                          self.terminated, 0.0,
                          complete_actions=len(self.actions) - before_actions,
                          automatic_actions=self.automatic_actions - before_automatic,
                          controller_actions=self.controller_actions - before_controller,
                          action_tokens=self.action_tokens - before_tokens)

    def _submit(self, action: tuple[str, ...], *, revision: str, controller: bool = False) -> None:
        assert self.client is not None
        if len(self.actions) >= self.max_actions:
            raise EpisodeActionLimit("episode action limit exceeded during crystal sphere control")
        self.last_action = action
        self.submitted_actions += 1
        self.total_submitted_actions += 1
        try:
            self.state = decision_response(self.client.submit(action, revision=revision))
        except BaseException:
            self.close()
            raise
        self.received_actions += 1
        self.total_received_actions += 1
        self._record_action(action, automatic=False, controller=controller)
        self._record_progress()

    def _record_action(self, action: tuple[str, ...], *, automatic: bool,
                       controller: bool = False) -> None:
        self.actions.append(action)
        self.action_tokens += len(action)
        self.total_action_tokens += len(action)
        if automatic:
            self.automatic_actions += 1
            self.total_automatic_actions += 1
        elif controller:
            self.controller_actions += 1
            self.total_controller_actions += 1
        else:
            self.external_actions += 1
            self.total_external_actions += 1

    def _record_progress(self) -> None:
        assert self.state is not None
        if not self.progress.ended:
            reward = self.progress.advance(self.state)
            self.total_reward += reward
            self._pending_reward += reward

    def _drain_automatic(self) -> None:
        assert self.state is not None and self.client is not None
        while True:
            self._record_progress()
            self._drain_crystal()
            command = automatic_command(self.state)
            if command is None:
                return
            remaining = self.max_actions - len(self.actions)
            if remaining < 1:
                raise EpisodeActionLimit("episode action limit exceeded during automatic advance")
            try:
                result = advance(self.client, self.state,
                                 max_steps=min(MAX_AUTOMATIC_STEPS, remaining))
            except BaseException:
                self.close()
                raise
            for step in result.steps:
                space = ActionSpace.from_response(step.before)
                tokens = next(tokens for tokens, wire in space.commands.items()
                              if wire == step.command)
                self.last_action = tokens
                self.submitted_actions += 1
                self.received_actions += 1
                self.total_submitted_actions += 1
                self.total_received_actions += 1
                self._record_action(tokens, automatic=True)
                self.state = step.after
                self._record_progress()
                if step.completed:
                    self.automatic_completed += 1
                else:
                    self.automatic_incomplete += 1
                self.automatic_runs.append({"command": deepcopy(step.command),
                                            "completed": step.completed,
                                            "stop": result.stop})
            self.state = result.state
            self._update_crystal_result()
            if result.stop == "pending" and self.terminated:
                self._automatic_terminal_incomplete = True
                self.close()
                raise ProtocolError("automatic terminal operation is incomplete")
            if result.stop == "pending" and automatic_command(self.state) is not None:
                self.close()
                raise ProtocolError("pending automatic operation has no external selection boundary")
            if result.stop in {"pending", "terminal", "external", "empty"}:
                return
            if result.stop == "no_progress" or not result.steps:
                self.close()
                raise ProtocolError("automatic advance made no progress")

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
            self._submit(action, revision=space.revision, controller=True)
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
        if self._automatic_terminal_incomplete:
            raise ProtocolError("automatic terminal operation is incomplete")
        act, floor = self.progress.position
        return EpisodeResult(self.character, self.seed,
                             bool(self.state["victory"]) if not truncated else False,
                             self.progress.floors, act, floor, len(self.actions), self.total_reward,
                             truncated=truncated,
                             smith_cancellations=self.smith_cancellations,
                             smith_reentry_blocks=self.smith_reentry_blocks,
                             crystal_sessions=self.crystal_sessions,
                             crystal_actions=self.crystal_actions,
                             crystal_runs=deepcopy(self.crystal_runs),
                             external_actions=self.external_actions,
                             automatic_actions=self.automatic_actions,
                             controller_actions=self.controller_actions,
                             action_tokens=self.action_tokens,
                             automatic_completed=self.automatic_completed,
                             automatic_incomplete=self.automatic_incomplete)

    def finish(self, *, truncate_at_limit: bool = False) -> EpisodeResult | None:
        """Finish a terminal game, or explicitly accept the evaluation action budget."""
        if self._outcome is not None:
            return self.result()
        if self.state is None:
            return None
        truncated = not self.terminated
        if truncated and not (truncate_at_limit and len(self.actions) >= self.max_actions):
            return None
        try:
            if not truncated:
                self.adapter.encode(self.state)
                if (not self.progress.ended
                        or self.submitted_actions != self.received_actions
                        or self.received_actions != len(self.actions)
                        or self._crystal_inventory is not None):
                    raise ProtocolError("terminal game is not healthy for completion")
            self._outcome = self._result(truncated=truncated)
        except BaseException:
            self.close()
            raise
        if self.reuse_engine and not truncated and self.client is not None:
            self._reuse_ready = True
        else:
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
                "automatic_policy_version": self.automatic_policy_version,
                "automatic_runs": deepcopy(self.automatic_runs),
                "automatic_terminal_incomplete": self._automatic_terminal_incomplete,
                "external_actions": self.external_actions,
                "automatic_actions": self.automatic_actions,
                "controller_actions": self.controller_actions,
                "action_tokens": self.action_tokens,
                "last_response": self.state}

    def close(self) -> None:
        self._reuse_ready = False
        if self.client is not None:
            client = self.client
            self.client = None
            client.close()


@dataclass
class RolloutCollector:
    session: GameSession
    seed: int
    next_episode: int = 0
    episodes: list[EpisodeResult] = field(default_factory=list)
    pending: list[Transition] = field(default_factory=list)
    start_actions: int = 0

    @property
    def collected_actions(self) -> int:
        return self.session.total_received_actions - self.start_actions

    def progress_snapshot(self) -> dict[str, Any]:
        return {"actions": self.collected_actions, "policy_transitions": len(self.pending),
                "completed_games": len(self.episodes),
                "sessions": [self.session.progress_snapshot()],
                "episodes": [row.progress_snapshot() for row in self.episodes]}

    def collect(self, actor: ActorCritic, count: int, *,
                progress_callback: ProgressCallback | None = None) -> list[Transition]:
        if count < 1:
            raise ValueError("rollout size must be positive")
        self.pending = []
        self.episodes = []
        self.start_actions = self.session.total_received_actions
        while self.collected_actions < count:
            if not self.session.active:
                index = self.next_episode
                self.next_episode += 1  # Never reuse a seed after failed/abandoned initialization.
                self.session.start(CHARACTERS[index % len(CHARACTERS)],
                                   f"rl-train-{self.seed}-{index}")
                if progress_callback is not None:
                    progress_callback({**self.progress_snapshot(), "total_actions": count})
                result = self.session.finish()
                if result is not None:
                    self.episodes.append(result)
                    if progress_callback is not None:
                        progress_callback({**self.progress_snapshot(), "total_actions": count})
                    continue
                if self.collected_actions >= count:
                    break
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
                 rest_site_guard: bool = False, crystal_controller: str = "disabled",
                 reuse_engine: bool = False,
                 automatic_policy_version: int = AUTOMATIC_POLICY_VERSION) -> None:
        if num_envs < 1:
            raise ValueError("num_envs must be positive")
        self.sessions = [GameSession(factory, per_floor=per_floor, max_actions=max_actions,
                                     rest_site_guard=rest_site_guard,
                                     crystal_controller=crystal_controller,
                                     reuse_engine=reuse_engine,
                                     automatic_policy_version=automatic_policy_version)
                         for _ in range(num_envs)]
        self.pool = ThreadPoolExecutor(max_workers=num_envs, thread_name_prefix="rl-engine")
        self.seed = seed
        self.next_episode = 0
        self.episodes: list[EpisodeResult] = []
        self.pending: list[Transition] = []
        self.timings: dict[str, float] = {}
        self.start_counts = (0, 0)
        self.start_automatic = 0
        self.start_controller = 0
        self.start_tokens = 0
        self.requested_actions = 0

    def action_counts(self) -> tuple[int, int]:
        return (sum(s.total_submitted_actions for s in self.sessions),
                sum(s.total_received_actions for s in self.sessions))

    @property
    def collected_actions(self) -> int:
        return self.action_counts()[1] - self.start_counts[1]

    @property
    def collected_automatic_actions(self) -> int:
        return sum(s.total_automatic_actions for s in self.sessions) - self.start_automatic

    @property
    def collected_controller_actions(self) -> int:
        return sum(s.total_controller_actions for s in self.sessions) - self.start_controller

    @property
    def collected_action_tokens(self) -> int:
        return sum(s.total_action_tokens for s in self.sessions) - self.start_tokens

    @property
    def overshoot(self) -> int:
        return max(0, self.collected_actions - self.requested_actions)

    def progress_snapshot(self) -> dict[str, Any]:
        return {"actions": self.collected_actions, "policy_transitions": len(self.pending),
                "automatic_actions": self.collected_automatic_actions,
                "controller_actions": self.collected_controller_actions,
                "action_tokens": self.collected_action_tokens, "overshoot": self.overshoot,
                "completed_games": len(self.episodes),
                "sessions": [session.progress_snapshot() for session in self.sessions],
                "episodes": [row.progress_snapshot() for row in self.episodes]}

    def collect(self, actor: ActorCritic, count: int, *,
                progress_callback: ProgressCallback | None = None) -> list[Transition]:
        if count < len(self.sessions):
            raise ValueError("rollout_size must be at least num_envs")
        self.pending = []
        self.episodes = []
        self.start_counts = self.action_counts()
        self.start_automatic = sum(s.total_automatic_actions for s in self.sessions)
        self.start_controller = sum(s.total_controller_actions for s in self.sessions)
        self.start_tokens = sum(s.total_action_tokens for s in self.sessions)
        self.requested_actions = count
        self.timings = {"engine_seconds": 0.0, "inference_seconds": 0.0}
        lanes: list[list[Transition]] = [[] for _ in self.sessions]
        while self.collected_actions < count:
            size = min(count - self.collected_actions, len(self.sessions))
            selected = list(enumerate(self.sessions[:size]))
            started = time.monotonic()
            futures = []
            for _, session in selected:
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
            active = []
            for index, session in selected:
                result = session.finish()
                if result is not None:
                    self.episodes.append(result)
                else:
                    active.append((index, session))
            if self.collected_actions >= count:
                if progress_callback is not None:
                    progress_callback({**self.progress_snapshot(), "total_actions": count})
                break
            if not active:
                continue
            prepared = [session.prepare() for _, session in active]
            started = time.monotonic()
            choices = actor.sample_many([p[0] for p in prepared], [p[1] for p in prepared])
            self.timings["inference_seconds"] += time.monotonic() - started
            started = time.monotonic()
            jobs = [self.pool.submit(session.apply, pair[0], pair[1],
                                     choice[0], choice[1], choice[2])
                    for (_, session), pair, choice in zip(active, prepared, choices, strict=True)]
            self._finish(jobs)
            rows = [job.result() for job in jobs]
            self.timings["engine_seconds"] += time.monotonic() - started
            for (index, _), row in zip(active, rows, strict=True):
                lanes[index].append(row)
            self.pending.extend(rows)
            for _, session in active:
                result = session.finish()
                if result is not None:
                    self.episodes.append(result)
            if progress_callback is not None:
                progress_callback({**self.progress_snapshot(), "total_actions": count})
        # Reuse the next sampled value inside each lane; only its tail needs a forward pass.
        tails = [i for i, lane in enumerate(lanes) if lane and not lane[-1].terminated]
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
