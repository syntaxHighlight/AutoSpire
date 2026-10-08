"""Durable complete training rounds, frozen initial policy and sampling reservations."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from autospire.policy.artifacts import load_policy, source_path
from autospire.policy.model import PolicyConfig, PolicyModel
from autospire.training.rl.actor import ActorCritic
from autospire.training.rl.config import TrainConfig, signature
from autospire.training.rl.evaluation import evaluation_jobs
from autospire.training.rl.randomness import restore_rng, rng_state
from autospire.training.rl.rollout import ParallelCollector, write_json


def atomic_save(path: Path, state: dict[str, Any]) -> None:
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def file_hash(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


class TrainingRun:
    """Only completed PPO updates may replace the restart point.

    Sampling reservations are deliberately separate: failed rounds discard their
    parameters but never reuse seeds already submitted to an engine.
    """

    def __init__(self, config: TrainConfig, *, resume: bool, engine_hash: str) -> None:
        self.config = config
        self.output = Path(config.output)
        self.checkpoint_path = self.output / "checkpoint.pt"
        self.initial_path = self.output / "initial.pt"
        self.cursor_path = self.output / "sampling-cursor.json"
        if not resume and self.output.exists() and any(self.output.iterdir()):
            raise ValueError("output is not empty; use a new directory or --resume")
        if resume and not self.checkpoint_path.is_file():
            raise ValueError("no complete checkpoint to resume")
        self.output.mkdir(parents=True, exist_ok=True)
        self.completed = self.updates = self.actions = self.episodes = self.next_episode = 0
        self.history: list[dict[str, Any]] = []
        self._sampling_round: int | None = None
        state = self._restore(engine_hash) if resume else None
        if state is None:
            self._initialize(engine_hash)
        else:
            self.actor = ActorCritic(PolicyModel(PolicyConfig(**state["policy_config"])))
            self.actor.to(config.device)
            self.actor.load_state_dict(state["actor"], strict=True)
            self.completed, self.updates, self.actions = (
                state["round"], state["updates"], state["actions"])
            self.episodes, self.next_episode = state["episodes"], state["next_episode"]
            self.history = state["history"]
        self.optimizer = torch.optim.AdamW(self.actor.parameters(), lr=config.ppo.learning_rate,
                                          weight_decay=0)
        if state is not None:
            self.optimizer.load_state_dict(state["optimizer"])
            restore_rng(state, config.device)
            if self.cursor_path.exists():
                self.next_episode = max(self.next_episode,
                                        json.loads(self.cursor_path.read_text())["next_episode"])
        else:
            self._checkpoint(self.next_episode, self.history)
        if resume:
            write_json(self.output / "metrics.json", self.history)
        write_json(self.output / "resolved-config.json", asdict(config))

    def _restore(self, engine_hash: str) -> dict[str, Any]:
        state: dict[str, Any] = torch.load(self.checkpoint_path, map_location="cpu",
                                           weights_only=True)
        if state["version"] != 1 or state["signature"] != signature(self.config):
            raise ValueError("resume configuration mismatch")
        manifest = json.loads((self.output / "manifest.json").read_text())
        if (manifest["engine_sha256"] != engine_hash or
                manifest["initial_sha256"] != file_hash(self.initial_path)):
            raise ValueError("engine or frozen initial policy changed")
        if self.config.rounds < state["round"]:
            raise ValueError("rounds is smaller than completed rounds")
        return state

    def _initialize(self, engine_hash: str) -> None:
        config = self.config
        source = source_path(Path(config.model))
        policy = load_policy(source)
        self.actor = ActorCritic(policy).to(config.device)
        atomic_save(self.initial_path, {"policy_config": policy.policy_config.to_dict(),
                                       "model": policy.state_dict()})
        write_json(self.output / "manifest.json", {
            "source": str(source.resolve()), "initial_sha256": file_hash(self.initial_path),
            "engine_sha256": engine_hash, "signature": signature(config),
            "evaluation_jobs": evaluation_jobs(config.seed, config.eval_games_per_character),
            "evaluation": {"selection": "greedy", "minimum_games": config.eval_minimum_games,
                           "method": "paired bootstrap, Bonferroni 12 intervals",
                           "bootstrap_samples": config.bootstrap_samples},
            "progress": "sum of forward floor increments across acts",
            "sampling": "synchronous concurrent engines, batched policy inference",
            "torch": str(torch.__version__),
        })

    def _checkpoint(self, next_episode: int, history: list[dict[str, Any]]) -> None:
        latest = history[-1] if history else {}
        atomic_save(self.checkpoint_path, {
            "version": 1, "signature": signature(self.config),
            "round": latest.get("round", 0), "updates": latest.get("updates", 0),
            "actions": latest.get("actions", 0), "episodes": latest.get("episodes", 0),
            "next_episode": next_episode, "history": history,
            "policy_config": self.actor.policy.policy_config.to_dict(),
            "actor": self.actor.state_dict(), "optimizer": self.optimizer.state_dict(),
            **rng_state(self.config.device),
        })

    def reserve_sampling(self, next_episode: int, round_number: int) -> None:
        self._sampling_round = round_number
        write_json(self.cursor_path, {
            "next_episode": next_episode + self.config.rollout_size,
            "reserved_for_round": round_number,
        })

    def commit(self, entry: dict[str, Any], next_episode: int) -> None:
        if entry["round"] != self.completed + 1:
            raise ValueError("training rounds must be committed in order")
        history = [*self.history, entry]
        self._checkpoint(next_episode, history)
        self.completed, self.actions, self.updates, self.episodes = (
            entry["round"], entry["actions"], entry["updates"], entry["episodes"])
        self.history, self.next_episode = history, next_episode
        write_json(self.cursor_path, {"next_episode": next_episode, "reserved_for_round": None})
        write_json(self.output / "metrics.json", history)

    def evaluation_pending(self) -> bool:
        frequency = self.config.eval_every
        return bool(frequency and self.completed and
                    (self.completed % frequency == 0 or self.completed == self.config.rounds) and
                    not (self.output / f"comparison-{self.completed:06d}.json").exists())

    def finish(self, *, stopped: bool) -> dict[str, Any]:
        self.actor.policy.save_pretrained(self.output / "model")
        result = {"status": "stopped" if stopped else "budget_complete", "round": self.completed,
                  "actions": self.actions, "updates": self.updates, "episodes": self.episodes,
                  "evaluation_enabled": bool(self.config.eval_every),
                  "checkpoint": str(self.checkpoint_path), "goal_achieved": False}
        comparison_path = self.output / f"comparison-{self.completed:06d}.json"
        if comparison_path.exists():
            verdict = json.loads(comparison_path.read_text())["verdict"]
            result.update(verdict=verdict, goal_achieved=verdict == "improved")
        write_json(self.output / "result.json", result)
        return result

    def fail(self, error: BaseException, phase: str, collector: ParallelCollector) -> int:
        # Never persist live parameters here: an optimizer may have partially updated them.
        durable = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
        submitted, received = collector.action_counts()
        unfinished = (phase in {"sampling", "updating"} and
                      self._sampling_round is not None and durable["round"] < self._sampling_round)
        write_json(self.output / "failure.json", {
            "phase": phase, "type": type(error).__name__, "message": str(error),
            "last_complete_round": durable["round"],
            "discarded_sampling_actions": received - collector.start_counts[1] if unfinished else 0,
            "attempted_sampling_actions": submitted - collector.start_counts[0] if unfinished else 0,
            "next_episode": collector.next_episode, "games": collector.diagnostic(),
        })
        write_json(self.output / "result.json", {
            "status": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
            "round": durable["round"], "actions": durable["actions"], "goal_achieved": False,
            "failure": str(self.output / "failure.json"), "checkpoint": str(self.checkpoint_path),
        })
        return int(durable["round"])
