"""Local PPO experiment entrypoint, durable update boundaries and paired evaluation."""

import hashlib
import json
import math
import random
import signal
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from statistics import mean
from typing import Any

import torch
import yaml  # type: ignore[import-untyped]

from autospire.engine import EngineClient
from autospire.monitoring import LocalMonitor
from autospire.policy import PolicyConfig, PolicyModel
from autospire.ppo import PPOConfig, update
from autospire.rl_diagnostics import fixed_diagnostics
from autospire.rl_evaluation import compare, evaluate, evaluation_jobs
from autospire.rl_policy import ActorCritic, load_policy
from autospire.rollout import EngineFactory, EpisodeResult, ParallelCollector, write_json


@dataclass(frozen=True)
class TrainConfig:
    model: str = ".local/training/pretrained/model"
    output: str = ".local/rl/first"
    engine: str = "vendor/sts2-cli"
    device: str = "cpu"
    threads: int = 2
    num_envs: int = 4
    rollout_size: int = 256
    rounds: int = 10
    seed: int = 42
    reward_per_floor: float = 0.005
    max_episode_actions: int = 10000
    rest_site_guard: bool = False
    crystal_controller: str = "disabled"
    engine_timeout: float = 30.0
    eval_every: int = 10
    eval_games_per_character: int = 20
    eval_minimum_games: int = 20
    bootstrap_samples: int = 2000
    trackio: bool = True
    dashboard: bool = True
    compile: bool = False
    compile_backend: str = "inductor"
    diagnostics: bool = True
    probe_every: int = 10
    probe_samples: int = 16
    ppo: PPOConfig = field(default_factory=PPOConfig)

    def validate(self) -> None:
        if not self.model or not self.output or not self.engine:
            raise ValueError("model, output and engine paths must be nonempty")
        for name in ("threads", "num_envs", "rollout_size", "rounds", "max_episode_actions",
                     "eval_games_per_character", "eval_minimum_games", "bootstrap_samples"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.eval_every < 0 or self.rollout_size < self.num_envs:
            raise ValueError("invalid evaluation frequency or rollout_size < num_envs")
        if not 0 < self.reward_per_floor <= 0.2:
            raise ValueError("reward_per_floor must be in (0, 0.2]")
        if not math.isfinite(self.engine_timeout) or self.engine_timeout <= 0:
            raise ValueError("engine_timeout must be positive and finite")
        if self.device not in {"cpu", "mps", "cuda"}:
            raise ValueError("device must be cpu, mps or cuda")
        if self.compile_backend not in {"inductor", "aot_eager"}:
            raise ValueError("compile_backend must be inductor or aot_eager")
        if self.crystal_controller not in {"disabled", "visible-v1"}:
            raise ValueError("crystal_controller must be disabled or visible-v1")
        if self.probe_every < 0 or self.probe_samples < 1:
            raise ValueError("probe_every must be nonnegative; probe_samples must be positive")
        self.ppo.validate()


class ConfigLoader(yaml.SafeLoader):  # type: ignore[misc]
    pass


def unique_mapping(loader: ConfigLoader, node: yaml.MappingNode) -> dict[str, Any]:
    result = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node)
        if not isinstance(key, str) or key in result:
            raise ValueError(f"invalid or duplicate configuration key: {key}")
        result[key] = loader.construct_object(value_node)
    return result


ConfigLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, unique_mapping)


def config_from_dict(raw: dict[str, Any]) -> TrainConfig:
    def checked(options: dict[str, Any], defaults: Any) -> dict[str, Any]:
        allowed = {f.name for f in fields(defaults)}
        if options.keys() - allowed:
            raise ValueError(f"unknown configuration keys: {options.keys() - allowed}")
        for name, value in options.items():
            expected = type(getattr(defaults, name))
            if expected is float:
                if type(value) not in (int, float):
                    raise ValueError(f"{name} must be numeric")
            elif type(value) is not expected:
                raise ValueError(f"{name} must be {expected.__name__}")
        return options
    raw = dict(raw)
    ppo_raw = raw.pop("ppo", {})
    if not isinstance(ppo_raw, dict):
        raise ValueError("ppo must be a mapping")
    ppo = PPOConfig(**checked(ppo_raw, PPOConfig()))
    config = TrainConfig(**checked(raw, TrainConfig()), ppo=ppo)
    config.validate()
    if config.device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS unavailable")
    if config.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable")
    return config


def read_config(path: Path) -> TrainConfig:
    raw = yaml.load(path.read_text(), Loader=ConfigLoader)
    if not isinstance(raw, dict):
        raise ValueError("configuration must be a mapping")
    return config_from_dict(raw)


def source_path(path: Path) -> Path:
    if path.is_file() or (path / "config.json").is_file():
        return path
    if (path / "model/config.json").is_file():
        return path / "model"
    checkpoints = sorted((path / "checkpoints").glob("step-*.pt"))
    if not checkpoints:
        raise ValueError(f"no compatible model or imitation checkpoint under {path}")
    return checkpoints[-1]


def signature(config: TrainConfig) -> dict[str, Any]:
    result = asdict(config)
    # Legacy runs used the unfiltered space; keep their resume signatures unchanged.
    if not config.rest_site_guard:
        result.pop("rest_site_guard")
    if config.crystal_controller == "disabled":
        result.pop("crystal_controller")
    for key in ("rounds", "trackio", "dashboard", "compile", "compile_backend",
                "diagnostics", "probe_every", "probe_samples"):
        result.pop(key)
    for key in ("model", "output", "engine"):
        result[key] = str(Path(result[key]).resolve())
    return result


def atomic_save(path: Path, state: dict[str, Any]) -> None:
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def file_hash(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def device_rng(device: str) -> Any:
    return (torch.mps.get_rng_state() if device == "mps" else
            torch.cuda.get_rng_state_all() if device == "cuda" else None)


def restore_rng(state: dict[str, Any], device: str) -> None:
    random.setstate(state["python_rng"])
    torch.set_rng_state(state["torch_rng"].cpu())
    if device == "mps":
        torch.mps.set_rng_state(state["device_rng"].cpu())
    elif device == "cuda":
        torch.cuda.set_rng_state_all(state["device_rng"])


def rng_state(device: str) -> dict[str, Any]:
    return {"python_rng": random.getstate(), "torch_rng": torch.get_rng_state(),
            "device_rng": device_rng(device)}


def episode_metrics(episodes: list[EpisodeResult], prefix: str) -> dict[str, float]:
    """Only completed games contribute; an empty rollout does not imply zero wins."""
    result = {f"{prefix}/completed_games": float(len(episodes))}
    if not episodes:
        return result
    groups = {"all": episodes}
    for episode in episodes:
        groups.setdefault(episode.character, []).append(episode)
    for name, rows in groups.items():
        result.update({
            f"{prefix}/{name}/win_rate": mean(float(row.victory) for row in rows),
            f"{prefix}/{name}/floors": mean(row.floors for row in rows),
            f"{prefix}/{name}/reward": mean(row.reward for row in rows),
            f"{prefix}/{name}/actions": mean(row.actions for row in rows),
            f"{prefix}/{name}/games": float(len(rows)),
        })
    return result


def comparison_metrics(comparison: dict[str, Any]) -> dict[str, float]:
    """Expose the exact paired report, including role-balanced macro results."""
    result = {}
    for group, metrics in {"macro": comparison["macro"], **comparison["characters"]}.items():
        prefix = f"rl/evaluation/{group}"
        if "games" in metrics:
            result[f"{prefix}/games"] = float(metrics["games"])
        for metric in ("win_rate", "floors"):
            for value in ("baseline", "candidate", "delta"):
                result[f"{prefix}/{metric}/{value}"] = float(metrics[metric][value])
            low, high = metrics[metric]["interval"]
            result[f"{prefix}/{metric}/interval_low"] = float(low)
            result[f"{prefix}/{metric}/interval_high"] = float(high)
    result["rl/evaluation/improved"] = float(comparison["verdict"] == "improved")
    return result


def dashboard_metrics(values: dict[str, Any]) -> dict[str, float]:
    """A bounded dashboard; full measurements remain in the experiment's JSON files."""
    names = {
        "rl/evaluation/macro/floors/baseline": "overview/floors_initial",
        "rl/evaluation/macro/floors/candidate": "overview/floors_current",
        "rl/evaluation/macro/win_rate/baseline": "overview/win_rate_initial",
        "rl/evaluation/macro/win_rate/candidate": "overview/win_rate_current",
        "rl/approximate_kl": "overview/approximate_kl",
        "rl/explained_variance": "overview/explained_variance",
        "rl/sampling_actions_per_second": "overview/actions_per_second",
        "rl/update_completion_percent": "diagnostics/update_completion_percent",
        "rl/stopping_kl_ratio": "diagnostics/stopping_kl_ratio",
        "rl/value_error_relative": "diagnostics/value_error_relative",
        "rl/crystal_games": "overview/crystal_games",
    }
    return {target: float(values[source]) for source, target in names.items() if source in values}


def run_training(
    config: TrainConfig, *, resume: bool = False, factory: EngineFactory | None = None,
) -> dict[str, Any]:
    config.validate()
    torch.set_num_threads(config.threads)
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    output = Path(config.output)
    if not resume and output.exists() and any(output.iterdir()):
        raise ValueError("output is not empty; use a new directory or --resume")
    if resume and not (output / "checkpoint.pt").is_file():
        raise ValueError("no complete checkpoint to resume")
    output.mkdir(parents=True, exist_ok=True)
    dll = Path(config.engine) / "src/Sts2Headless/bin/Debug/net9.0/Sts2Headless.dll"
    engine_hash = file_hash(dll) if factory is None else "injected-test-transport"
    if factory is None:
        def factory() -> EngineClient:
            return EngineClient(Path(config.engine), timeout=config.engine_timeout)
    manifest_path = output / "manifest.json"
    checkpoint_path = output / "checkpoint.pt"
    initial_path = output / "initial.pt"
    history: list[dict[str, Any]] = []
    completed = updates = actions = completed_episodes = 0
    next_episode = 0
    if resume:
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if state["version"] != 1 or state["signature"] != signature(config):
            raise ValueError("resume configuration mismatch")
        manifest = json.loads(manifest_path.read_text())
        if manifest["engine_sha256"] != engine_hash or manifest["initial_sha256"] != file_hash(initial_path):
            raise ValueError("engine or frozen initial policy changed")
        actor = ActorCritic(PolicyModel(PolicyConfig(**state["policy_config"]))).to(config.device)
        actor.load_state_dict(state["actor"], strict=True)
        completed, updates, actions = state["round"], state["updates"], state["actions"]
        completed_episodes = state["episodes"]
        next_episode = state["next_episode"]
        history = state["history"]
        if config.rounds < completed:
            raise ValueError("rounds is smaller than completed rounds")
    else:
        source = source_path(Path(config.model))
        policy = load_policy(source)
        actor = ActorCritic(policy).to(config.device)
        atomic_save(initial_path, {"policy_config": policy.policy_config.to_dict(),
                                   "model": policy.state_dict()})
        manifest = {"source": str(source.resolve()), "initial_sha256": file_hash(initial_path),
                    "engine_sha256": engine_hash, "signature": signature(config),
                    "evaluation_jobs": evaluation_jobs(config.seed, config.eval_games_per_character),
                    "evaluation": {"selection": "greedy", "minimum_games": config.eval_minimum_games,
                                   "method": "paired bootstrap, Bonferroni 12 intervals",
                                   "bootstrap_samples": config.bootstrap_samples},
                    "progress": "sum of forward floor increments across acts",
                    "sampling": "synchronous concurrent engines, batched policy inference",
                    "torch": str(torch.__version__)}
        write_json(manifest_path, manifest)
    optimizer = torch.optim.AdamW(actor.parameters(), lr=config.ppo.learning_rate, weight_decay=0)
    if resume:
        optimizer.load_state_dict(state["optimizer"])
        restore_rng(state, config.device)
    collector = ParallelCollector(factory, num_envs=config.num_envs, seed=config.seed,
                                  per_floor=config.reward_per_floor,
                                  max_actions=config.max_episode_actions,
                                  rest_site_guard=config.rest_site_guard,
                                  crystal_controller=config.crystal_controller)
    # The cursor is persisted before each batch to avoid reusing abandoned game seeds.
    cursor_path = output / "sampling-cursor.json"
    if resume and cursor_path.exists():
        next_episode = max(next_episode, json.loads(cursor_path.read_text())["next_episode"])
    collector.next_episode = next_episode
    monitor = None
    stopping = False
    interrupt_count = 0
    phase = "initializing"

    def checkpoint() -> None:
        atomic_save(checkpoint_path, {
            "version": 1, "signature": signature(config), "round": completed,
            "updates": updates, "actions": actions, "episodes": completed_episodes,
            "next_episode": collector.next_episode, "history": history,
            "policy_config": actor.policy.policy_config.to_dict(), "actor": actor.state_dict(),
            "optimizer": optimizer.state_dict(), **rng_state(config.device),
        })

    def interrupt(signum: int, frame: Any) -> None:
        nonlocal stopping, interrupt_count
        interrupt_count += 1
        stopping = True
        if phase != "updating" or interrupt_count > 1:
            raise KeyboardInterrupt
        print("Stop requested; finishing this complete PPO update before saving.", flush=True)

    def evaluate_current(baseline: list[EpisodeResult]) -> None:
        nonlocal phase
        phase = "candidate evaluation"
        candidate = evaluate(actor, factory, jobs, num_envs=config.num_envs,
                             rest_site_guard=config.rest_site_guard,
                             crystal_controller=config.crystal_controller,
                             max_actions=config.max_episode_actions,
                             per_floor=config.reward_per_floor,
                             destination=output / f"evaluation-{completed:06d}.json")
        comparison = compare(baseline, candidate, seed=config.seed,
                             minimum_games=config.eval_minimum_games,
                             bootstrap_samples=config.bootstrap_samples)
        write_json(output / f"comparison-{completed:06d}.json", comparison)
        if monitor:
            monitor.log(dashboard_metrics(comparison_metrics(comparison)), step=completed)

    previous_handler = signal.signal(signal.SIGINT, interrupt)
    try:
        write_json(output / "resolved-config.json", asdict(config))
        if not resume:
            checkpoint()  # Even an error in the first rollout has an intact restart point.
        if config.trackio:
            monitor = LocalMonitor(output, {**asdict(config), "logging": {
                "diagnostics": True, "dashboard": config.dashboard, "project": "autospire-rl",
            }}, resume=resume)
        if config.compile:
            print(f"PPO torch.compile: {config.compile_backend}; first calls include compilation. "
                  "Use --no-compile to disable.", flush=True)
            actor.policy.compile_backbones(config.compile_backend)
        jobs = evaluation_jobs(config.seed, config.eval_games_per_character)
        baseline_path = output / "baseline.json"
        baseline: list[EpisodeResult] = []
        if config.eval_every:
            phase = "baseline evaluation"
            if baseline_path.exists() and json.loads(baseline_path.read_text()).get("complete"):
                baseline = [EpisodeResult(**r) for r in json.loads(baseline_path.read_text())["episodes"]]
            else:
                preserved = rng_state(config.device)
                initial = ActorCritic(load_policy(initial_path)).to(config.device)
                initial.requires_grad_(False)
                try:
                    if config.compile:
                        initial.policy.compile_backbones(config.compile_backend)
                    baseline = evaluate(initial, factory, jobs, num_envs=config.num_envs,
                                        rest_site_guard=config.rest_site_guard,
                                        crystal_controller=config.crystal_controller,
                                        max_actions=config.max_episode_actions,
                                        per_floor=config.reward_per_floor, destination=baseline_path)
                finally:
                    del initial
                    restore_rng(preserved, config.device)
            if monitor:
                baseline_summary = episode_metrics(baseline, "rl/baseline")
                monitor.log({
                    f"overview/{metric}_initial": mean(
                        baseline_summary[f"rl/baseline/{role}/{metric}"]
                        for role in {episode.character for episode in baseline}
                    )
                    for metric in ("floors", "win_rate")
                }, step=completed)
            # A crash after saving an update but during evaluation must not skip that evaluation.
            if (resume and completed and
                (completed % config.eval_every == 0 or completed == config.rounds) and
                not (output / f"comparison-{completed:06d}.json").exists()):
                evaluate_current(baseline)
        for round_number in range(completed + 1, config.rounds + 1):
            phase = "sampling"
            # Each action can start at most one new game, plus currently empty lanes.
            write_json(cursor_path, {"next_episode": collector.next_episode + config.rollout_size,
                                     "reserved_for_round": round_number})
            started = time.monotonic()
            batch = collector.collect(actor, config.rollout_size)
            sampling_seconds = time.monotonic() - started
            probe_metrics: dict[str, float] = {}
            probe_path = output / "diagnostic-samples.json"
            if config.diagnostics and config.probe_every and not probe_path.exists():
                probe_metrics = fixed_diagnostics(
                    actor, batch, path=probe_path, samples=config.probe_samples,
                    seed=config.seed, anchor_round=completed,
                )
            phase = "updating"
            started = time.monotonic()
            metrics = update(actor, optimizer, batch, config.ppo)
            update_seconds = time.monotonic() - started
            if config.diagnostics and config.probe_every and (
                round_number % config.probe_every == 0 or round_number == config.rounds
            ):
                anchor_seconds = probe_metrics.get("seconds", 0.0)
                probe_metrics = fixed_diagnostics(
                    actor, batch, path=probe_path, samples=config.probe_samples,
                    seed=config.seed, anchor_round=round_number,
                )
                probe_metrics["seconds"] += anchor_seconds
            completed = round_number
            updates += int(metrics["updates"])
            actions += len(batch)
            completed_episodes += len(collector.episodes)
            entry = {**metrics, "round": completed, "actions": actions, "updates": updates,
                     "minibatch_updates": int(metrics["updates"]),
                     "episodes": completed_episodes, "sampling_seconds": sampling_seconds,
                     "update_seconds": update_seconds, **collector.timings,
                     "completed_games": [asdict(row) for row in collector.episodes]}
            if config.crystal_controller != "disabled":
                entry["crystal_games"] = sum(row.crystal_sessions > 0
                                             for row in collector.episodes)
            entry["sampling_actions_per_second"] = len(batch) / max(sampling_seconds, 1e-9)
            entry.update({f"probe/{key}": value for key, value in probe_metrics.items()})
            history.append(entry)
            checkpoint()
            write_json(cursor_path, {"next_episode": collector.next_episode,
                                     "reserved_for_round": None})
            phase = "logging"
            write_json(output / "metrics.json", history)
            visible = dashboard_metrics({f"rl/{k}": v for k, v in entry.items()})
            print(json.dumps({"round": completed, "actions": actions, **visible}), flush=True)
            if monitor:
                monitor.log(visible, step=completed)
            if stopping:
                break
            if config.eval_every and (completed % config.eval_every == 0 or completed == config.rounds):
                evaluate_current(baseline)
        phase = "exporting"
        actor.policy.save_pretrained(output / "model")
        result = {"status": "stopped" if stopping else "budget_complete", "round": completed,
                  "actions": actions, "updates": updates, "episodes": completed_episodes,
                  "evaluation_enabled": bool(config.eval_every),
                  "checkpoint": str(checkpoint_path), "goal_achieved": False}
        comparison_path = output / f"comparison-{completed:06d}.json"
        if comparison_path.exists():
            verdict = json.loads(comparison_path.read_text())["verdict"]
            result.update(verdict=verdict, goal_achieved=verdict == "improved")
        write_json(output / "result.json", result)
        return result
    except BaseException as error:
        # No save here: parameters may be halfway through a failed update.
        collector.pool.shutdown(wait=True)
        durable = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        durable_round = durable["round"]
        submitted, received = collector.action_counts()
        unfinished = phase in {"sampling", "updating"}
        write_json(output / "failure.json", {
            "phase": phase, "type": type(error).__name__, "message": str(error),
            "last_complete_round": durable_round,
            "discarded_sampling_actions": received - collector.start_counts[1] if unfinished else 0,
            "attempted_sampling_actions": submitted - collector.start_counts[0] if unfinished else 0,
            "next_episode": collector.next_episode, "games": collector.diagnostic(),
        })
        write_json(output / "result.json", {
            "status": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
            "round": durable_round, "actions": durable["actions"], "goal_achieved": False,
            "failure": str(output / "failure.json"), "checkpoint": str(checkpoint_path),
        })
        raise
    finally:
        signal.signal(signal.SIGINT, previous_handler)
        collector.close()
        if monitor:
            monitor.close()
