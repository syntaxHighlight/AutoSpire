"""Validated configuration for complete PPO training rounds."""

import math
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import torch
import yaml  # type: ignore[import-untyped]

from autospire.game.automatic import AUTOMATIC_POLICY_VERSION
from autospire.training.rl.ppo import PPOConfig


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
    reuse_engine: bool = False
    automatic_policy_version: int = AUTOMATIC_POLICY_VERSION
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
        if type(self.reuse_engine) is not bool:
            raise ValueError("reuse_engine must be bool")
        if (type(self.automatic_policy_version) is not int
                or self.automatic_policy_version != AUTOMATIC_POLICY_VERSION):
            raise ValueError("unsupported automatic_policy_version")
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




def signature(config: TrainConfig) -> dict[str, Any]:
    result = asdict(config)
    # Legacy runs used the unfiltered space; keep their resume signatures unchanged.
    if not config.rest_site_guard:
        result.pop("rest_site_guard")
    if config.crystal_controller == "disabled":
        result.pop("crystal_controller")
    if not config.reuse_engine:
        result.pop("reuse_engine")
    for key in ("rounds", "trackio", "dashboard", "compile", "compile_backend",
                "diagnostics", "probe_every", "probe_samples"):
        result.pop(key)
    for key in ("model", "output", "engine"):
        result[key] = str(Path(result[key]).resolve())
    return result
