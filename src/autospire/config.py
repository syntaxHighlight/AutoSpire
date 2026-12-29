"""Validation and declarative stdlib dataclass codec for model and training configurations."""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from dataclasses import MISSING, dataclass, field, replace
from dataclasses import fields as dataclass_fields
from fractions import Fraction
from math import isfinite
from pathlib import Path
from re import Match, fullmatch, sub
from typing import Any, Literal, TypeGuard, cast

from autospire.json_types import JSONObject, JSONValue, json_object, load_json

type Precision = Literal["float32", "bfloat16"]
type LearningRateSchedule = Literal["constant", "linear", "cosine"]

PROJECT_CONFIG = Path("configs/autospire.yaml")
DEFAULT_MAX_GRAD_NORM = 1.2
DEFAULT_CRITIC_MAX_GRAD_NORM = 1.5
DEFAULT_BEHAVIOR_LOG_PROBABILITY_TOLERANCE = 0.005
DEFAULT_PPO_CLIP_EPS = 0.2
DEFAULT_TRAINING_MEMORY_BUDGET_MIB = 12_288
DEFAULT_ROLLOUT_BATCH_WAIT_MS = 2
DEFAULT_ROLLOUT_BATCH_WORK_LIMIT = 65_536
DEFAULT_CRITIC_LAYERS = 4
DEFAULT_NONCOMBAT_MAP_DEPTH = 5
DEFAULT_ADAM_BETAS = (0.9, 0.999)
DEFAULT_ADAM_EPSILON = 1e-8
DEFAULT_MUON_MOMENTUM = 0.95
DEFAULT_MUON_NESTEROV = True
DEFAULT_MUON_NS_STEPS = 5
_FLOAT32_MAX = float.fromhex("0x1.fffffep127")
DEFAULT_CHARACTER_EXPERT_CHARACTERS = ("Ironclad", "Silent", "Defect", "Regent", "Necrobinder", "Fool")
DEFAULT_SCENE_EXPERT_SCENES = ("combat", "card_select", "map", "meta")
_PLAYABLE_CHARACTERS = frozenset(DEFAULT_CHARACTER_EXPERT_CHARACTERS)
_KNOWN_SCENES = frozenset(DEFAULT_SCENE_EXPERT_SCENES)


def preset_paths(project_config: Path = PROJECT_CONFIG, **overrides: Path | None) -> dict[str, Path]:
    defaults = read_config(project_config) if any(path is None for path in overrides.values()) else {}
    return {
        name: path if path is not None else (project_config.parent / string(defaults, name)).resolve()
        for name, path in overrides.items()
    }


def normalize_character_name(value: str) -> str:
    return value.strip().upper().removeprefix("CHARACTER.")


def normalize_seed(value: str) -> str:
    return value.strip().upper().replace("O", "0").replace("I", "1")


def _expand_layer_letters(expression: str, *, field_name: str) -> str:
    def expand(match: Match[str]) -> str:
        first, last = map(ord, match.groups())
        if first > last:
            raise ValueError(f"{field_name} ranges must be ascending, as in [A-D]")
        return "".join(map(chr, range(first, last + 1)))

    return sub(r"\[([A-Z])-([A-Z])\]", expand, "".join(expression.split()))


def scene_feed_forward_width(width: int) -> int:
    """Dense SwiGLU width, matched to the active shared and expert branches of the V5 preset."""
    return 3 * width


def parse_scene_schedule(schedule: str) -> str:
    expanded = _expand_layer_letters(schedule, field_name="sceneLayers")
    if not fullmatch(r"[A-Z]+", expanded):
        raise ValueError("sceneLayers must contain uppercase layer letters or ranges such as [A-H]")
    return expanded


def integer(fields: JSONObject, key: str, default: int | None = None, *, minimum: int = 1) -> int:
    value = fields.get(key)
    if value is None:
        value = default
    if type(value) is not int or value < minimum:
        raise ValueError(f"{key} must be an integer of at least {minimum}")
    return value


def _optional_integer(fields: JSONObject, key: str, *, minimum: int = 1) -> int | None:
    return None if fields.get(key) is None else integer(fields, key, minimum=minimum)


def _training_budget_mib(fields: JSONObject) -> int:
    configured = _optional_integer(fields, "trainingMemoryBudgetMiB")
    override = os.environ.get("AUTOSPIRE_TRAINING_MEMORY_BUDGET_MIB")
    if override is not None:
        if not override.isdecimal() or int(override) < 1:
            raise ValueError("AUTOSPIRE_TRAINING_MEMORY_BUDGET_MIB must be a positive integer")
        return int(override)
    if configured is not None:
        return configured

    from torch import cuda

    from kernels.torch_device import default_device

    device = default_device()
    if device.type != "cuda":
        return DEFAULT_TRAINING_MEMORY_BUDGET_MIB
    total_mib = cuda.get_device_properties(device).total_memory >> 20
    return max(1024, max((total_mib * 85 // 100) - 1024, total_mib - 8192))


def real(fields: JSONObject, key: str, default: float | None = None, *, minimum: float = 0) -> float:
    value = fields.get(key)
    if value is None:
        value = default
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value < minimum:
        raise ValueError(f"{key} must be a finite number of at least {minimum}")
    return float(value)


def string(fields: JSONObject, key: str, default: str | None = None) -> str:
    value = fields.get(key)
    if value is None:
        value = default
    if not isinstance(value, str) or not value:
        raise ValueError(f"{key} must be a nonempty string")
    return value


def flag(fields: JSONObject, key: str, default: bool | None = False) -> bool:
    value = fields.get(key)
    if value is None:
        value = default
    if not isinstance(value, bool):
        raise ValueError(f"{key} must be a boolean")
    return value


def _is_config_value(value: object) -> TypeGuard[JSONValue]:
    if value is None or isinstance(value, (str, bool, int)):
        return True
    if isinstance(value, float):
        return isfinite(value)
    if isinstance(value, list):
        return all(_is_config_value(item) for item in value)
    if isinstance(value, dict):
        return all(isinstance(key, str) and _is_config_value(item) for key, item in value.items())
    return False


def _merge_config_dicts(base: JSONObject, override: JSONObject) -> JSONObject:
    merged: JSONObject = dict(base)
    for key, value in override.items():
        existing = merged.get(key)
        if isinstance(existing, dict) and isinstance(value, dict):
            merged[key] = _merge_config_dicts(existing, value)
        else:
            merged[key] = value
    return merged


def read_config(path: Path, *, _seen: frozenset[Path] = frozenset()) -> JSONObject:
    resolved = path.resolve()
    if resolved in _seen:
        raise ValueError(f"Cyclic extends in configuration {path}")
    if path.suffix.lower() == ".json":
        data = json_object(load_json(path.read_bytes()), str(path))
    else:
        from ruamel.yaml import YAML
        from ruamel.yaml.error import YAMLError

        try:
            value: object = YAML(typ="safe", pure=True).load(path)
            if not _is_config_value(value):
                raise ValueError(f"{path} must use string keys and JSON-compatible values")
        except YAMLError as error:
            raise ValueError(f"Invalid configuration {path}\n{error}") from error
        except RecursionError as error:
            raise ValueError(f"{path} contains cyclic aliases or too many nested values") from error
        data = json_object(value, str(path))
    if "extends" in data:
        extends = data["extends"]
        if not isinstance(extends, str) or not extends:
            raise ValueError(f"{path}: extends must be a nonempty relative path")
        parent = read_config(path.parent / extends, _seen=_seen | {resolved})
        child = {key: value for key, value in data.items() if key != "extends"}
        return _merge_config_dicts(parent, child)
    return data


# ============================================================================
# Declarative stdlib dataclass JSON codec (zero external dependencies)
# ============================================================================

def _to_camel(name: str) -> str:
    head, *tail = name.split("_")
    return head + "".join(part.capitalize() for part in tail)


@dataclass(frozen=True, slots=True)
class _CodecSpec:
    kind: Literal["int", "real", "str", "bool", "nested", "custom"]
    key: str | None = None
    minimum: float | None = None
    optional: bool = False
    omit_default: bool = False
    nested_cls: type[Any] | None = None
    decoder: Callable[[JSONObject, str], Any] | None = None
    encoder: Callable[[Any], JSONValue] | None = None


def _codec_field(
    kind: Literal["int", "real", "str", "bool", "nested", "custom"],
    *,
    default: Any = MISSING,
    key: str | None = None,
    minimum: float | None = None,
    optional: bool = False,
    omit_default: bool = False,
    nested_cls: type[Any] | None = None,
    decoder: Callable[[JSONObject, str], Any] | None = None,
    encoder: Callable[[Any], JSONValue] | None = None,
) -> Any:
    spec = _CodecSpec(
        kind=kind, key=key, minimum=minimum, optional=optional, omit_default=omit_default,
        nested_cls=nested_cls, decoder=decoder, encoder=encoder,
    )
    if default is MISSING:
        return field(metadata={"codec": spec})
    return field(default=default, metadata={"codec": spec})


def _decode_dataclass[T](cls: type[T], raw: JSONObject, *, reject_unknown: bool = False, label: str = "") -> T:
    dc_fields = dataclass_fields(cast(Any, cls))
    if reject_unknown:
        allowed = {
            (spec.key or _to_camel(f.name))
            for f in dc_fields
            if (spec := f.metadata.get("codec")) is not None
        }
        unknown = sorted(set(raw) - allowed)
        if unknown:
            prefix = f"{label} " if label else ""
            raise ValueError(f"Unknown {prefix}fields: {', '.join(unknown)}")
    kwargs: dict[str, Any] = {}
    for f in dc_fields:
        spec: _CodecSpec | None = f.metadata.get("codec")
        if spec is None:
            continue
        key = spec.key or _to_camel(f.name)
        has_default = f.default is not MISSING
        default_val: Any = f.default if has_default else None
        if spec.kind == "custom":
            assert spec.decoder is not None
            kwargs[f.name] = spec.decoder(raw, key)
        elif spec.kind == "nested":
            assert spec.nested_cls is not None
            val = raw.get(key)
            if val is None:
                if spec.optional:
                    kwargs[f.name] = None
                elif has_default:
                    kwargs[f.name] = default_val
                else:
                    kwargs[f.name] = spec.nested_cls.from_json(json_object(val, key))
            else:
                kwargs[f.name] = spec.nested_cls.from_json(json_object(val, key))
        elif spec.kind == "int":
            minimum = 1 if spec.minimum is None else int(spec.minimum)
            if spec.optional:
                if key not in raw:
                    kwargs[f.name] = default_val
                else:
                    kwargs[f.name] = _optional_integer(raw, key, minimum=minimum)
            else:
                kwargs[f.name] = integer(raw, key, default_val if has_default else None, minimum=minimum)
        elif spec.kind == "real":
            minimum_f = 0.0 if spec.minimum is None else float(spec.minimum)
            if spec.optional:
                if key not in raw:
                    kwargs[f.name] = default_val
                else:
                    kwargs[f.name] = real(raw, key, minimum=minimum_f) if raw[key] is not None else None
            else:
                kwargs[f.name] = real(raw, key, default_val if has_default else None, minimum=minimum_f)
        elif spec.kind == "str":
            if spec.optional:
                if key not in raw:
                    kwargs[f.name] = default_val
                else:
                    kwargs[f.name] = string(raw, key) if raw[key] is not None else None
            else:
                kwargs[f.name] = string(raw, key, default_val if has_default else None)
        elif spec.kind == "bool":
            kwargs[f.name] = flag(raw, key, default_val if has_default else None)
    return cls(**kwargs)


def _encode_dataclass(instance: Any) -> JSONObject:
    result: JSONObject = {}
    for f in dataclass_fields(instance):
        spec: _CodecSpec | None = f.metadata.get("codec")
        if spec is None:
            continue
        value = getattr(instance, f.name)
        if spec.optional and value is None and (f.default is MISSING or f.default is None):
            continue
        if spec.omit_default and f.default is not MISSING and value == f.default:
            continue
        key = spec.key or _to_camel(f.name)
        if spec.encoder is not None:
            result[key] = spec.encoder(value)
        elif spec.kind == "nested":
            result[key] = value.to_json()
        else:
            result[key] = value
    return result


# ============================================================================
# Configuration Dataclasses
# ============================================================================

@dataclass(frozen=True, slots=True)
class CriticConfig:
    layers: int = _codec_field("int", default=DEFAULT_CRITIC_LAYERS, minimum=1)
    readout_layers: int = _codec_field("int", default=1, minimum=0, omit_default=True)

    def __post_init__(self) -> None:
        if type(self.layers) is not int or self.layers < 1:
            raise ValueError("critic.layers must be an integer of at least 1")
        if type(self.readout_layers) is not int or self.readout_layers < 0:
            raise ValueError("critic.readoutLayers must be an integer of at least 0")

    @classmethod
    def from_json(cls, fields: JSONObject) -> CriticConfig:
        return _decode_dataclass(cls, fields, reject_unknown=True, label="critic")

    def to_json(self) -> JSONObject:
        return _encode_dataclass(self)


def _decode_expert_characters(raw: JSONObject, key: str) -> tuple[str, ...]:
    raw_characters = raw.get(key)
    if raw_characters is None:
        return DEFAULT_CHARACTER_EXPERT_CHARACTERS
    if not isinstance(raw_characters, list) or not all(isinstance(item, str) for item in raw_characters):
        raise ValueError("characterExperts.characters must be a list of character names")
    return tuple(cast(list[str], raw_characters))


def _decode_expert_scenes(raw: JSONObject, key: str) -> tuple[str, ...]:
    raw_scenes = raw.get(key)
    if raw_scenes is None:
        return DEFAULT_SCENE_EXPERT_SCENES
    if not isinstance(raw_scenes, list) or not all(isinstance(item, str) for item in raw_scenes):
        raise ValueError("sceneExperts.scenes must be a list of scene names")
    return tuple(cast(list[str], raw_scenes))


@dataclass(frozen=True, slots=True)
class SceneExpertsConfig:
    layers: str = _codec_field("str")
    expert_width: int = _codec_field("int", minimum=1)
    scenes: tuple[str, ...] = _codec_field(
        "custom", default=DEFAULT_SCENE_EXPERT_SCENES,
        decoder=_decode_expert_scenes, encoder=lambda vals: list(vals),
    )
    shared_width: int | None = _codec_field("int", default=None, minimum=1, optional=True)

    def __post_init__(self) -> None:
        expanded = _expand_layer_letters(self.layers, field_name="sceneExperts.layers")
        if not fullmatch(r"[A-Z]+", expanded) or len(set(expanded)) != len(expanded):
            raise ValueError(
                "sceneExperts.layers must contain distinct uppercase layer letters or ranges such as [A-H]"
            )
        object.__setattr__(self, "layers", expanded)
        if type(self.expert_width) is not int or self.expert_width < 1:
            raise ValueError("sceneExperts.expertWidth must be an integer of at least 1")
        if self.shared_width is not None and (type(self.shared_width) is not int or self.shared_width < 1):
            raise ValueError("sceneExperts.sharedWidth must be an integer of at least 1")
        if not self.scenes:
            raise ValueError("sceneExperts.scenes must be a nonempty list of scene names")
        seen: set[str] = set()
        canonical: list[str] = []
        for scene in self.scenes:
            if not isinstance(scene, str) or not scene.strip():
                raise ValueError("sceneExperts.scenes must contain nonempty scene names")
            trimmed = scene.strip()
            if trimmed not in _KNOWN_SCENES or trimmed in seen:
                raise ValueError(
                    f"sceneExperts.scenes must contain distinct known scene names from {DEFAULT_SCENE_EXPERT_SCENES}"
                )
            seen.add(trimmed)
            canonical.append(trimmed)
        missing_scenes = tuple(scene for scene in DEFAULT_SCENE_EXPERT_SCENES if scene not in seen)
        if missing_scenes:
            raise ValueError(
                f"sceneExperts.scenes must cover all 4 scenes {DEFAULT_SCENE_EXPERT_SCENES}; "
                f"missing: {', '.join(missing_scenes)}"
            )
        object.__setattr__(self, "scenes", tuple(canonical))

    def validate_shared_width(self, character_experts: CharacterExpertsConfig | None) -> None:
        """A layer with both expert types has one shared FFN."""
        if (
            self.shared_width is not None and character_experts is not None
            and self.shared_width != character_experts.shared_width
            and not set(self.layers).isdisjoint(character_experts.layers)
        ):
            raise ValueError("sceneExperts.sharedWidth must match characterExperts.sharedWidth on overlapping layers")

    @classmethod
    def from_json(cls, fields: JSONObject) -> SceneExpertsConfig:
        return _decode_dataclass(cls, fields, reject_unknown=True, label="sceneExperts")

    def to_json(self) -> JSONObject:
        return _encode_dataclass(self)


@dataclass(frozen=True, slots=True)
class CharacterExpertsConfig:
    layers: str = _codec_field("str")
    shared_width: int = _codec_field("int", minimum=1)
    expert_width: int = _codec_field("int", minimum=1)
    characters: tuple[str, ...] = _codec_field(
        "custom", default=DEFAULT_CHARACTER_EXPERT_CHARACTERS,
        decoder=_decode_expert_characters, encoder=lambda vals: list(vals),
    )

    def __post_init__(self) -> None:
        expanded = _expand_layer_letters(self.layers, field_name="characterExperts.layers")
        if not fullmatch(r"[A-Z]+", expanded) or len(set(expanded)) != len(expanded):
            raise ValueError(
                "characterExperts.layers must contain distinct uppercase layer letters or ranges such as [G-L]"
            )
        object.__setattr__(self, "layers", expanded)
        if type(self.shared_width) is not int or self.shared_width < 1:
            raise ValueError("characterExperts.sharedWidth must be an integer of at least 1")
        if type(self.expert_width) is not int or self.expert_width < 1:
            raise ValueError("characterExperts.expertWidth must be an integer of at least 1")
        if not self.characters:
            raise ValueError("characterExperts.characters must be a nonempty list of character names")
        normalized_seen: set[str] = set()
        canonical: list[str] = []
        for character in self.characters:
            if not isinstance(character, str) or not character.strip():
                raise ValueError("characterExperts.characters must contain nonempty character names")
            trimmed = character.strip()
            if not trimmed.isidentifier():
                raise ValueError("characterExperts.characters must use plain identifier names without dots or spaces")
            normalized = normalize_character_name(trimmed)
            if not normalized or normalized in normalized_seen:
                raise ValueError("characterExperts.characters must contain distinct character names")
            normalized_seen.add(normalized)
            canonical.append(trimmed)
        object.__setattr__(self, "characters", tuple(canonical))

    @classmethod
    def from_json(cls, fields: JSONObject) -> CharacterExpertsConfig:
        return _decode_dataclass(cls, fields, reject_unknown=True, label="characterExperts")

    def to_json(self) -> JSONObject:
        return _encode_dataclass(self)


@dataclass(frozen=True, slots=True)
class ModelConfig:
    width: int = _codec_field("int")
    heads: int = _codec_field("int")
    scene_schedule: str = _codec_field("str", key="sceneLayers")
    precision: Precision = _codec_field("str", default="float32")
    critic: CriticConfig = _codec_field("nested", default=CriticConfig(), nested_cls=CriticConfig)
    character_experts: CharacterExpertsConfig | None = _codec_field(
        "nested", default=None, optional=True, nested_cls=CharacterExpertsConfig,
    )
    scene_experts: SceneExpertsConfig | None = _codec_field(
        "nested", default=None, optional=True, nested_cls=SceneExpertsConfig,
    )
    noncombat_map_depth: int = _codec_field("int", default=DEFAULT_NONCOMBAT_MAP_DEPTH, minimum=0)
    logit_softcap: float | None = _codec_field("real", default=None, optional=True)

    def __post_init__(self) -> None:
        actor = parse_scene_schedule(self.scene_schedule)
        object.__setattr__(self, "scene_schedule", actor)
        if self.width % self.heads or self.width * 6 > 2**31 - 1:
            raise ValueError("Invalid model width or number of attention heads")
        if self.precision not in ("float32", "bfloat16"):
            raise ValueError("Unsupported model precision")
        if self.precision == "bfloat16" and self.width // self.heads not in range(8, 65, 8):
            raise ValueError("BF16 attention requires a head width in 8, 16, …, 64")
        if self.character_experts is not None and not set(self.character_experts.layers) <= set(actor):
            raise ValueError("characterExperts.layers must be a subset of sceneLayers")
        if self.scene_experts is not None and not set(self.scene_experts.layers) <= set(actor):
            raise ValueError("sceneExperts.layers must be a subset of sceneLayers")
        if self.scene_experts is not None:
            self.scene_experts.validate_shared_width(self.character_experts)
        if type(self.noncombat_map_depth) is not int or self.noncombat_map_depth < 0 or self.noncombat_map_depth > 2**31 - 1:
            raise ValueError("noncombatMapDepth must be a nonnegative int32")
        if self.logit_softcap is not None and (
            isinstance(self.logit_softcap, bool) or not isfinite(self.logit_softcap) or self.logit_softcap <= 0
        ):
            raise ValueError("logitSoftcap must be a positive finite number")

    @property
    def scene_layers(self) -> int:
        return len(self.scene_schedule)

    @property
    def actor_scene_layers(self) -> str:
        return self.scene_schedule

    @classmethod
    def from_json(cls, fields: JSONObject) -> ModelConfig:
        return _decode_dataclass(cls, fields, reject_unknown=True, label="model")

    def to_json(self) -> JSONObject:
        return _encode_dataclass(self)

    @property
    def architecture_digest(self) -> str:
        """Canonical SHA-256 fingerprint of ModelConfig + SceneSchema."""
        import hashlib
        import json

        from autospire.representation.scene_schema import default_scene_schema

        payload = {
            "model": self.to_json(),
            "scene_schema_digest": default_scene_schema().digest,
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True, slots=True)
class EngineConfig:
    fork: str = _codec_field("str")
    character: str = _codec_field("str")
    decision_budget: int = _codec_field("int")
    timeout_seconds: float = _codec_field("real")
    ascension: int | None = _codec_field("int", default=None, optional=True, minimum=0)

    def __post_init__(self) -> None:
        if not isinstance(self.fork, str) or not self.fork:
            raise ValueError("fork must be a nonempty string")
        if not isinstance(self.character, str) or not self.character:
            raise ValueError("character must be a nonempty string")
        if type(self.decision_budget) is not int or self.decision_budget < 1:
            raise ValueError("decisionBudget must be an integer of at least 1")
        if isinstance(self.timeout_seconds, bool) or not isfinite(self.timeout_seconds) or self.timeout_seconds <= 0:
            raise ValueError("timeoutSeconds must be positive")
        if self.ascension is not None and (type(self.ascension) is not int or not 0 <= self.ascension <= 10):
            raise ValueError("ascension must be in 0..10")

    @classmethod
    def from_json(cls, fields: JSONObject) -> EngineConfig:
        return _decode_dataclass(cls, fields, reject_unknown=True, label="engine")

    def to_json(self) -> JSONObject:
        return _encode_dataclass(self)


def _decode_eval_seeds(raw: JSONObject, key: str) -> tuple[str, ...]:
    raw_seeds: JSONValue = raw.get(key)
    if isinstance(raw_seeds, dict):
        unknown = sorted(set(raw_seeds) - {"prefix", "count"})
        if unknown:
            raise ValueError(f"Unknown evaluation.seeds fields: {', '.join(unknown)}")
        prefix = string(raw_seeds, "prefix")
        count = integer(raw_seeds, "count")
        raw_seeds = [f"{prefix}{index:02d}" for index in range(1, count + 1)]
    if not isinstance(raw_seeds, list) or not raw_seeds or not all(isinstance(seed, str) for seed in raw_seeds):
        raise ValueError("evaluation.seeds must be a nonempty seed list or an object with prefix and count")
    return tuple(cast(list[str], raw_seeds))


@dataclass(frozen=True, slots=True)
class EvaluationConfig:
    every_rounds: int = _codec_field("int")
    seeds: tuple[str, ...] = _codec_field("custom", decoder=_decode_eval_seeds, encoder=lambda s: list[JSONValue](s))
    greedy: bool = _codec_field("bool", default=True)

    def __post_init__(self) -> None:
        if type(self.every_rounds) is not int or self.every_rounds < 1:
            raise ValueError("everyRounds must be an integer of at least 1")
        if not isinstance(self.greedy, bool):
            raise ValueError("greedy must be a boolean")
        if not self.seeds or not all(isinstance(seed, str) for seed in self.seeds):
            raise ValueError("evaluation.seeds must be a nonempty seed list or an object with prefix and count")
        normalized = tuple(normalize_seed(seed) for seed in self.seeds)
        if len(normalized) != len(set(normalized)) or any(not seed or seed.startswith("GRP-") for seed in normalized):
            raise ValueError("evaluation.seeds need distinct nonempty held-out seeds")
        object.__setattr__(self, "seeds", normalized)

    @classmethod
    def from_json(cls, fields: JSONObject) -> EvaluationConfig:
        return _decode_dataclass(cls, fields, reject_unknown=True, label="evaluation")

    def to_json(self) -> JSONObject:
        return _encode_dataclass(self)


@dataclass(frozen=True, slots=True)
class OptimizerConfig:
    learning_rate: float
    weight_decay: float = 0.01
    critic_learning_rate_multiplier: float = 1.0
    learning_rate_schedule: LearningRateSchedule = "constant"
    warmup_updates: int = 0
    decay_updates: int | None = None
    min_learning_rate_ratio: float | None = None

    def __post_init__(self) -> None:
        if (
            isinstance(self.learning_rate, bool)
            or not isfinite(self.learning_rate)
            or not 0 < self.learning_rate <= _FLOAT32_MAX
        ):
            raise ValueError("learningRate must be positive")
        if isinstance(self.weight_decay, bool) or not isfinite(self.weight_decay) or not 0 <= self.weight_decay <= _FLOAT32_MAX:
            raise ValueError("weightDecay must be a finite nonnegative FP32 number")
        if (
            isinstance(self.critic_learning_rate_multiplier, bool)
            or not isfinite(self.critic_learning_rate_multiplier)
            or not 0 < self.critic_learning_rate_multiplier <= _FLOAT32_MAX
            or self.learning_rate * self.critic_learning_rate_multiplier > _FLOAT32_MAX
        ):
            raise ValueError("criticLearningRateMultiplier must be positive")
        if self.learning_rate_schedule not in ("constant", "linear", "cosine"):
            raise ValueError("learningRateSchedule must be constant, linear or cosine")
        if type(self.warmup_updates) is not int or self.warmup_updates < 0:
            raise ValueError("warmupUpdates must be a nonnegative integer")
        if self.learning_rate_schedule == "constant":
            if self.decay_updates is not None or self.min_learning_rate_ratio is not None:
                raise ValueError("decayUpdates and minLearningRateRatio require a linear or cosine learningRateSchedule")
        else:
            if type(self.decay_updates) is not int or self.decay_updates < 1:
                raise ValueError("decayUpdates must be an integer of at least 1")
            floor = 0.0 if self.min_learning_rate_ratio is None else self.min_learning_rate_ratio
            if isinstance(floor, bool) or not isfinite(floor) or not 0 <= floor <= 1:
                raise ValueError("minLearningRateRatio must be in [0, 1]")
            object.__setattr__(self, "min_learning_rate_ratio", float(floor))

    @classmethod
    def from_json(cls, fields: JSONObject) -> OptimizerConfig:
        schedule = cast(LearningRateSchedule, string(fields, "learningRateSchedule", "constant"))
        decay_updates = _optional_integer(fields, "decayUpdates")
        min_ratio = real(fields, "minLearningRateRatio") if fields.get("minLearningRateRatio") is not None else None
        return cls(
            learning_rate=real(fields, "learningRate"),
            weight_decay=real(fields, "weightDecay", 0.01),
            critic_learning_rate_multiplier=real(fields, "criticLearningRateMultiplier", 1.0),
            learning_rate_schedule=schedule,
            warmup_updates=integer(fields, "warmupUpdates", 0, minimum=0),
            decay_updates=decay_updates,
            min_learning_rate_ratio=min_ratio,
        )

    def to_json(self) -> JSONObject:
        result: JSONObject = {
            "learningRate": self.learning_rate,
            "weightDecay": self.weight_decay,
        }
        if self.critic_learning_rate_multiplier != 1.0:
            result["criticLearningRateMultiplier"] = self.critic_learning_rate_multiplier
        if self.learning_rate_schedule != "constant":
            assert self.decay_updates is not None
            assert self.min_learning_rate_ratio is not None
            result.update(decayUpdates=self.decay_updates, minLearningRateRatio=self.min_learning_rate_ratio)
        if self.warmup_updates or self.learning_rate_schedule != "constant":
            result.update(learningRateSchedule=self.learning_rate_schedule, warmupUpdates=self.warmup_updates)
        return result


@dataclass(frozen=True, slots=True)
class RolloutBatchConfig:
    concurrency: int
    batch_size: int
    work_limit: int = DEFAULT_ROLLOUT_BATCH_WORK_LIMIT

    def __post_init__(self) -> None:
        if type(self.concurrency) is not int or self.concurrency < 1:
            raise ValueError("rolloutConcurrency must be an integer of at least 1")
        if type(self.batch_size) is not int or self.batch_size < 1:
            raise ValueError("rolloutBatchSize must be an integer of at least 1")
        if type(self.work_limit) is not int or self.work_limit < 1:
            raise ValueError("rolloutBatchWorkLimit must be an integer of at least 1")

    @property
    def target_batch_width(self) -> int:
        return min(self.batch_size, self.concurrency)

    @property
    def wait_seconds(self) -> float:
        return DEFAULT_ROLLOUT_BATCH_WAIT_MS / 1000

    @classmethod
    def from_json(cls, fields: JSONObject, *, groups_per_round: int, group_size: int) -> RolloutBatchConfig:
        concurrency = (
            integer(fields, "rolloutConcurrency")
            if fields.get("rolloutConcurrency") is not None
            else default_rollout_concurrency(groups_per_round, group_size)
        )
        return cls(
            concurrency=concurrency,
            batch_size=integer(fields, "rolloutBatchSize", concurrency),
            work_limit=integer(fields, "rolloutBatchWorkLimit", DEFAULT_ROLLOUT_BATCH_WORK_LIMIT),
        )


@dataclass(frozen=True, slots=True)
class CurriculumConfig:
    max_ascension: int = _codec_field("int", default=10, minimum=0)
    initial_ascension: int = _codec_field("int", default=0, minimum=0)
    frontier_min_fraction: float = _codec_field("real", default=0.70)
    retention_fraction: float = _codec_field("real", default=0.10)
    frontier_preview_fraction: float = _codec_field("real", default=0.10)
    promotion_win_rate: float = _codec_field("real", default=0.55)
    force_promotion_win_rate: float = _codec_field("real", default=0.85)
    min_critic_ev: float = _codec_field("real", default=0.15)
    consecutive_passes: int = _codec_field("int", default=2)

    def __post_init__(self) -> None:
        if type(self.max_ascension) is not int or not 0 <= self.max_ascension <= 10:
            raise ValueError("curriculum.maxAscension must be an integer in 0..10")
        if type(self.initial_ascension) is not int or not 0 <= self.initial_ascension <= self.max_ascension:
            raise ValueError("curriculum.initialAscension must be an integer in 0..maxAscension")
        if type(self.consecutive_passes) is not int or self.consecutive_passes < 1:
            raise ValueError("curriculum.consecutivePasses must be a positive integer")
        if isinstance(self.promotion_win_rate, bool) or not 0 < self.promotion_win_rate <= 1:
            raise ValueError("curriculum.promotionWinRate must be in (0, 1]")
        if (
            isinstance(self.force_promotion_win_rate, bool)
            or not self.promotion_win_rate <= self.force_promotion_win_rate <= 1
        ):
            raise ValueError("curriculum.forcePromotionWinRate must be in [promotionWinRate, 1]")
        if isinstance(self.min_critic_ev, bool) or not 0 <= self.min_critic_ev <= 1:
            raise ValueError("curriculum.minCriticEv must be in [0, 1]")
        if isinstance(self.frontier_min_fraction, bool) or not 0 < self.frontier_min_fraction <= 1:
            raise ValueError("curriculum.frontierMinFraction must be in (0, 1]")
        if isinstance(self.retention_fraction, bool) or not 0 <= self.retention_fraction < 1:
            raise ValueError("curriculum.retentionFraction must be in [0, 1)")
        if Fraction(str(self.frontier_min_fraction)) + Fraction(str(self.retention_fraction)) > 1:
            raise ValueError("curriculum.frontierMinFraction and retentionFraction must sum to at most 1")
        # Preview groups come out of the frontier allocation.
        if isinstance(self.frontier_preview_fraction, bool) or not 0 <= self.frontier_preview_fraction <= 0.5:
            raise ValueError("curriculum.frontierPreviewFraction must be in [0, 0.5]")

    @classmethod
    def from_json(cls, fields: JSONObject) -> CurriculumConfig:
        if "forcePromotionWinRate" not in fields:
            promo = fields.get("promotionWinRate")
            if isinstance(promo, (int, float)) and not isinstance(promo, bool) and promo > 0.85:
                fields = {**fields, "forcePromotionWinRate": float(promo)}
        return _decode_dataclass(cls, fields, reject_unknown=True, label="curriculum")

    def to_json(self) -> JSONObject:
        return _encode_dataclass(self)


def _rollout_characters(value: JSONValue, default: str) -> tuple[str, ...]:
    if value is None:
        return (default,)
    if not isinstance(value, list) or not value:
        raise ValueError("rolloutCharacters must be a nonempty list of playable character names")
    characters: dict[str, None] = {}
    for character in value:
        if not isinstance(character, str) or character not in _PLAYABLE_CHARACTERS or character in characters:
            raise ValueError("rolloutCharacters must contain distinct playable short names")
        characters[character] = None
    return tuple(characters)


def default_rollout_ascension(character: str) -> int:
    return 10 if normalize_character_name(character) in ("DEFECT", "REGENT") else 9


def _rollout_ascensions(value: JSONValue, characters: tuple[str, ...]) -> dict[str, int]:
    if value is None:
        return {name: default_rollout_ascension(name) for name in characters}
    if not isinstance(value, dict) or set(value) != set(characters):
        raise ValueError("rolloutAscensions must specify exactly the rolloutCharacters")
    result: dict[str, int] = {}
    for name in characters:
        level = value[name]
        if type(level) is not int or not 0 <= level <= 10:
            raise ValueError(f"rolloutAscensions.{name} must be an integer in 0..10")
        result[name] = level
    return result


_DEFAULT_FORK_SCENE_WEIGHTS: dict[str, float] = {
    "meta": 0.14,
    "card_select": 0.10,
    "map": 0.04,
    "combat_entry": 0.05,
}
_FORK_SCENE_KEYS = frozenset(_DEFAULT_FORK_SCENE_WEIGHTS)


@dataclass(frozen=True, slots=True)
class ForkingConfig:
    """Ex-ante shared-prefix counterfactual branching for Y-tree RLOO groups."""

    enabled: bool = True
    group_rate: float = 1.0
    min_round: int = 0
    min_ascension: int = 0
    min_win_rate: float | None = None
    max_win_rate: float | None = None
    scene_weights: dict[str, float] = field(default_factory=lambda: dict(_DEFAULT_FORK_SCENE_WEIGHTS))
    min_entropy: float = 0.25
    min_floor: int = 1
    suffix_causal_beta: float = 0.35
    critic_rank_weight: float = 0.05

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError("forking.enabled must be a boolean")
        if isinstance(self.group_rate, bool) or not 0 < self.group_rate <= 1:
            raise ValueError("forking.groupRate must be in (0, 1]")
        if type(self.min_round) is not int or self.min_round < 0:
            raise ValueError("forking.minRound must be a nonnegative integer")
        if type(self.min_ascension) is not int or self.min_ascension < 0:
            raise ValueError("forking.minAscension must be a nonnegative integer")
        if self.min_win_rate is not None and (
            isinstance(self.min_win_rate, bool) or not 0 <= float(self.min_win_rate) <= 1
        ):
            raise ValueError("forking.minWinRate must be in [0, 1]")
        if self.max_win_rate is not None and (
            isinstance(self.max_win_rate, bool) or not 0 <= float(self.max_win_rate) <= 1
        ):
            raise ValueError("forking.maxWinRate must be in [0, 1]")
        if (
            self.min_win_rate is not None
            and self.max_win_rate is not None
            and float(self.min_win_rate) > float(self.max_win_rate)
        ):
            raise ValueError("forking.minWinRate must not exceed forking.maxWinRate")
        if not isinstance(self.scene_weights, dict):
            raise ValueError("forking.sceneWeights must be a mapping")
        unknown_scenes = sorted(set(self.scene_weights) - _FORK_SCENE_KEYS)
        if unknown_scenes:
            raise ValueError(f"Unknown forking.sceneWeights keys: {', '.join(unknown_scenes)}")
        for name, weight in self.scene_weights.items():
            if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not 0 <= float(weight) <= 1:
                raise ValueError(f"forking.sceneWeights.{name} must be in [0, 1]")
        if isinstance(self.min_entropy, bool) or not isfinite(self.min_entropy) or self.min_entropy < 0:
            raise ValueError("forking.minEntropy must be finite and nonnegative")
        if type(self.min_floor) is not int or self.min_floor < 0:
            raise ValueError("forking.minFloor must be a nonnegative integer")
        if isinstance(self.suffix_causal_beta, bool) or not 0 <= self.suffix_causal_beta <= 1:
            raise ValueError("forking.suffixCausalBeta must be in [0, 1]")
        if isinstance(self.critic_rank_weight, bool) or not 0 <= self.critic_rank_weight <= 1:
            raise ValueError("forking.criticRankWeight must be in [0, 1]")

    @classmethod
    def from_json(cls, fields: JSONObject) -> ForkingConfig:
        allowed = frozenset({
            "enabled", "groupRate", "minRound", "minAscension", "minWinRate", "maxWinRate",
            "sceneWeights", "minEntropy", "minFloor", "suffixCausalBeta", "criticRankWeight",
        })
        unknown = sorted(set(fields) - allowed)
        if unknown:
            raise ValueError(f"Unknown forking fields: {', '.join(unknown)}")
        enabled = fields.get("enabled", True)
        if not isinstance(enabled, bool):
            raise ValueError("forking.enabled must be a boolean")
        raw_weights = fields.get("sceneWeights")
        if raw_weights is None:
            weights = dict(_DEFAULT_FORK_SCENE_WEIGHTS)
        else:
            raw_obj = json_object(raw_weights, "forking.sceneWeights")
            weights = dict(_DEFAULT_FORK_SCENE_WEIGHTS)
            for k, v in raw_obj.items():
                if k not in _FORK_SCENE_KEYS:
                    raise ValueError(f"Unknown forking.sceneWeights keys: {k}")
                if isinstance(v, bool) or not isinstance(v, (int, float)):
                    raise ValueError(f"forking.sceneWeights.{k} must be a real number")
                weights[k] = float(v)
        min_wr = None if fields.get("minWinRate") is None else real(fields, "minWinRate")
        max_wr = None if fields.get("maxWinRate") is None else real(fields, "maxWinRate")
        return cls(
            enabled=enabled,
            group_rate=real(fields, "groupRate", 1.0),
            min_round=integer(fields, "minRound", 0, minimum=0),
            min_ascension=integer(fields, "minAscension", 0, minimum=0),
            min_win_rate=min_wr,
            max_win_rate=max_wr,
            scene_weights=weights,
            min_entropy=real(fields, "minEntropy", 0.25),
            min_floor=integer(fields, "minFloor", 1, minimum=0),
            suffix_causal_beta=real(fields, "suffixCausalBeta", 0.35),
            critic_rank_weight=real(fields, "criticRankWeight", 0.05),
        )

    def to_json(self) -> JSONObject:
        out: JSONObject = {
            "enabled": self.enabled,
            "groupRate": self.group_rate,
            "minRound": self.min_round,
            "minAscension": self.min_ascension,
            "sceneWeights": {k: float(self.scene_weights.get(k, 0.0)) for k in sorted(_FORK_SCENE_KEYS)},
            "minEntropy": self.min_entropy,
            "minFloor": self.min_floor,
            "suffixCausalBeta": self.suffix_causal_beta,
            "criticRankWeight": self.critic_rank_weight,
        }
        if self.min_win_rate is not None:
            out["minWinRate"] = self.min_win_rate
        if self.max_win_rate is not None:
            out["maxWinRate"] = self.max_win_rate
        return out


_TRAINING_CONFIG_FIELDS = frozenset({
    "rounds", "groupsPerRound", "groupSize", "trainingSeed",
    "checkpointEveryRounds", "checkpointArchiveEveryRounds",
    "rolloutCharacters", "rolloutAscensions", "curriculum", "forking",
    "rolloutConcurrency", "rolloutBatchSize", "rolloutBatchWorkLimit",
    "trainingMemoryBudgetMiB",
    "learningRate", "criticLearningRateMultiplier", "weightDecay",
    "maxGradNorm", "criticMaxGradNorm", "criticWarmupRounds",
    "learningRateSchedule", "warmupUpdates", "decayUpdates", "minLearningRateRatio",
    "combatPolicyShare", "combatLambda", "betweenCausalBeta",
    "combatEntropyWeight", "betweenCombatEntropyWeight",
    "ppoEpochs", "updateMinibatches", "targetKl", "ppoClipEps",
    "engine", "evaluation",
})


class RLOOError(ValueError):
    """A trajectory, option, or model result fails the synchronous update contract."""


@dataclass(frozen=True, slots=True)
class RLOOOptions:
    combat_lambda: float = _codec_field("real", default=0.985)
    between_causal_beta: float = _codec_field("real", default=0.25)
    combat_policy_share: float = _codec_field("real", default=0.65)
    max_grad_norm: float | None = _codec_field("real", default=DEFAULT_MAX_GRAD_NORM, optional=True)
    critic_max_grad_norm: float = _codec_field("real", default=DEFAULT_CRITIC_MAX_GRAD_NORM)
    critic_warmup_rounds: int = _codec_field("int", default=0, minimum=0)
    policy_update_enabled: bool = True
    ppo_epochs: int = _codec_field("int", default=1)
    update_minibatches: int = _codec_field("int", default=4)
    target_kl: float | None = _codec_field("real", default=0.02, optional=True)
    combat_entropy_weight: float = _codec_field("real", default=0.0025)
    between_combat_entropy_weight: float = _codec_field("real", default=0.006)
    behavior_log_probability_tolerance: float = DEFAULT_BEHAVIOR_LOG_PROBABILITY_TOLERANCE
    ppo_clip_eps: float = _codec_field("real", default=DEFAULT_PPO_CLIP_EPS)
    fork_suffix_causal_beta: float = 0.35
    critic_fork_rank_weight: float = 0.0

    def __post_init__(self) -> None:
        for key, value in (
            ("behaviorLogProbabilityTolerance", self.behavior_log_probability_tolerance),
            ("combatEntropyWeight", self.combat_entropy_weight),
            ("betweenCombatEntropyWeight", self.between_combat_entropy_weight),
        ):
            if isinstance(value, bool) or not 0 <= value <= _FLOAT32_MAX:
                raise RLOOError(f"{key} must be finite and nonnegative")
        for key, value in (
            ("combatLambda", self.combat_lambda),
            ("betweenCausalBeta", self.between_causal_beta),
            ("combatPolicyShare", self.combat_policy_share),
            ("forkSuffixCausalBeta", self.fork_suffix_causal_beta),
            ("criticForkRankWeight", self.critic_fork_rank_weight),
        ):
            if isinstance(value, bool) or not 0 <= value <= 1:
                raise RLOOError(f"{key} must be in [0, 1]")
        if self.max_grad_norm is not None and (not isfinite(self.max_grad_norm) or self.max_grad_norm <= 0):
            raise RLOOError("maxGradNorm must be positive and finite")
        if not isfinite(self.critic_max_grad_norm) or self.critic_max_grad_norm <= 0:
            raise RLOOError("criticMaxGradNorm must be positive and finite")
        if type(self.critic_warmup_rounds) is not int or self.critic_warmup_rounds < 0:
            raise RLOOError("criticWarmupRounds must be a nonnegative integer")
        if not isinstance(self.policy_update_enabled, bool):
            raise RLOOError("policy_update_enabled must be a boolean")
        if not isfinite(self.ppo_clip_eps) or self.ppo_clip_eps <= 0:
            raise RLOOError("ppoClipEps must be positive and finite")
        if type(self.ppo_epochs) is not int or self.ppo_epochs < 1:
            raise RLOOError("ppoEpochs must be an integer >= 1")
        if type(self.update_minibatches) is not int or self.update_minibatches < 1:
            raise RLOOError("updateMinibatches must be an integer >= 1")
        if self.target_kl is not None and (not isfinite(self.target_kl) or self.target_kl <= 0):
            raise RLOOError("targetKl must be positive and finite")

    @property
    def entropy_enabled(self) -> bool:
        return self.combat_entropy_weight > 0 or self.between_combat_entropy_weight > 0

    @classmethod
    def from_config(cls, fields: JSONObject) -> RLOOOptions:
        return _decode_dataclass(cls, fields)


def default_rollout_concurrency(groups_per_round: int, group_size: int) -> int:
    planned = groups_per_round * group_size
    return max(1, planned - min(64, planned // 4))


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    fields: JSONObject
    rounds: int
    groups_per_round: int
    group_size: int
    training_seed: int
    engine: EngineConfig
    evaluation: EvaluationConfig | None
    optimizer: OptimizerConfig
    rollout: RolloutBatchConfig
    training_memory_budget_mib: int
    rollout_characters: tuple[str, ...]
    rollout_ascensions: dict[str, int]
    rloo_options: RLOOOptions
    curriculum: CurriculumConfig | None = None
    forking: ForkingConfig | None = None
    checkpoint_every_rounds: int | None = None
    checkpoint_archive_every_rounds: int = 1024

    def __post_init__(self) -> None:
        if type(self.rounds) is not int or self.rounds < 1:
            raise ValueError("rounds must be an integer of at least 1")
        if type(self.groups_per_round) is not int or self.groups_per_round < 1:
            raise ValueError("groupsPerRound must be an integer of at least 1")
        if type(self.group_size) is not int or self.group_size < 2:
            raise ValueError("groupSize must be an integer of at least 2")
        if type(self.training_seed) is not int or not 0 <= self.training_seed < 2**64:
            raise ValueError("trainingSeed exceeds the unsigned 64-bit range")
        if not self.rloo_options.behavior_log_probability_tolerance:
            raise ValueError("behaviorLogProbabilityTolerance must be positive")
        if self.curriculum is not None and (self.evaluation is None or not self.evaluation.greedy):
            raise ValueError("curriculum requires a configured greedy evaluation")
        if (
            self.forking is not None
            and self.forking.enabled
            and self.curriculum is None
            and (self.forking.min_win_rate is not None or self.forking.max_win_rate is not None)
        ):
            raise ValueError("forking win-rate gating (minWinRate/maxWinRate) requires curriculum")

    @classmethod
    def from_json(cls, fields: JSONObject) -> TrainingConfig:
        unknown = sorted(set(fields) - _TRAINING_CONFIG_FIELDS)
        if unknown:
            raise ValueError(f"Unknown training fields: {', '.join(unknown)}")
        engine = EngineConfig.from_json(json_object(fields.get("engine"), "engine"))
        rounds = integer(fields, "rounds")
        groups_per_round = integer(fields, "groupsPerRound")
        group_size = integer(fields, "groupSize", minimum=2)
        training_seed = integer(fields, "trainingSeed", minimum=0)
        checkpoint_every_rounds = _optional_integer(fields, "checkpointEveryRounds", minimum=0)
        checkpoint_archive_every_rounds = integer(fields, "checkpointArchiveEveryRounds", 1024, minimum=0)
        rollout = RolloutBatchConfig.from_json(fields, groups_per_round=groups_per_round, group_size=group_size)
        rloo_options = RLOOOptions.from_config(fields)
        memory_budget_mib = _training_budget_mib(fields)
        optimizer = OptimizerConfig.from_json(fields)
        raw_evaluation = fields.get("evaluation")
        evaluation = (
            EvaluationConfig.from_json(json_object(raw_evaluation, "evaluation"))
            if raw_evaluation is not None
            else None
        )
        characters = _rollout_characters(fields.get("rolloutCharacters"), engine.character)
        raw_curriculum = fields.get("curriculum")
        curriculum = (
            CurriculumConfig.from_json(json_object(raw_curriculum, "curriculum"))
            if raw_curriculum is not None
            else None
        )
        raw_forking = fields.get("forking")
        forking = (
            ForkingConfig.from_json(json_object(raw_forking, "forking"))
            if raw_forking is not None
            else None
        )
        if forking is not None and forking.enabled:
            rloo_options = replace(
                rloo_options,
                fork_suffix_causal_beta=forking.suffix_causal_beta,
                critic_fork_rank_weight=forking.critic_rank_weight,
            )
        return cls(
            fields=fields,
            rounds=rounds,
            groups_per_round=groups_per_round,
            group_size=group_size,
            training_seed=training_seed,
            engine=engine,
            evaluation=evaluation,
            optimizer=optimizer,
            rollout=rollout,
            training_memory_budget_mib=memory_budget_mib,
            rollout_characters=characters,
            rollout_ascensions=_rollout_ascensions(fields.get("rolloutAscensions"), characters),
            curriculum=curriculum,
            forking=forking,
            rloo_options=rloo_options,
            checkpoint_every_rounds=checkpoint_every_rounds,
            checkpoint_archive_every_rounds=checkpoint_archive_every_rounds,
        )

    @property
    def rollout_concurrency(self) -> int:
        return self.rollout.concurrency

    def optimizer_configuration(self) -> JSONObject:
        return self.optimizer.to_json()


def validate_character_experts(model_config: ModelConfig, characters: Sequence[str]) -> None:
    """Validate that configured character experts cover all requested rollout/evaluation characters."""
    if model_config.character_experts is None:
        return
    expert_characters = {normalize_character_name(name) for name in model_config.character_experts.characters}
    missing_characters = [
        name for name in characters
        if normalize_character_name(name) not in expert_characters
    ]
    if missing_characters:
        raise ValueError(
            f"model.characterExperts.characters is missing rollout characters: {', '.join(missing_characters)}"
        )


def validate_rl_training_config(model_config: ModelConfig, configuration: TrainingConfig) -> None:
    """Validate static compatibility between model architecture and RL training options before collector startup."""
    validate_character_experts(model_config, configuration.rollout_characters)
