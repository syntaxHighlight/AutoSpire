"""Validation and declarative stdlib dataclass codec for model and training configurations."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import MISSING, dataclass, field
from dataclasses import fields as dataclass_fields
from fractions import Fraction
from math import isfinite
from pathlib import Path
from re import Match, fullmatch, sub
from typing import Any, Literal, Self, TypeGuard, cast

from autospire.json_types import JSONObject, JSONValue, json_object, load_json

type Precision = Literal["float32", "bfloat16"]
type LearningRateSchedule = Literal["constant", "linear", "cosine"]

PROJECT_CONFIG = Path("configs/autospire.yaml")
DEFAULT_MAX_GRAD_NORM = 1.2
DEFAULT_CRITIC_MAX_GRAD_NORM = 1.5
DEFAULT_CRITIC_TRUNK_GRAD_SCALE = 0.5
DEFAULT_BEHAVIOR_LOG_PROBABILITY_TOLERANCE = 0.005
DEFAULT_EFFICIENCY_PENALTY = 0.0
DEFAULT_DIFFERENCE_CONFLICT_THRESHOLD = 0.45
DEFAULT_SCENE_ENCODER_EMA_DECAY = 0.98
DEFAULT_ADVANTAGE_NORM_FLOOR = 0.02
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
    tile = 32 if width % 32 == 0 else 1
    return tile * round(8 * width / (3 * tile))


def parse_scene_schedule(schedule: str) -> tuple[str, str]:
    expanded = _expand_layer_letters(schedule, field_name="sceneLayers")
    if "|" not in expanded:
        if not fullmatch(r"[A-Z]+", expanded):
            raise ValueError(
                "sceneLayers must contain uppercase layer letters or ranges such as [A-H] or [A-H] | I"
            )
        return expanded, ""
    actor, _, successor = expanded.partition("|")
    if not fullmatch(r"[A-Z]+", actor) or not fullmatch(r"[A-Z]+", successor):
        raise ValueError(
            "sceneLayers must contain uppercase layer letters or ranges such as [A-D] on both sides of one '|'"
        )
    if set(actor) & set(successor):
        raise ValueError("sceneLayers successor layers after '|' must be disjoint from actor layers")
    return actor, successor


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
    return max(1024, (total_mib * 85 // 100) - 1024)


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


_UNSET = object()


@dataclass(frozen=True, slots=True)
class _CodecSpec:
    kind: Literal["int", "real", "str", "bool", "nested", "custom"]
    key: str | None = None
    minimum: float | None = None
    optional: bool = False
    omit_default: bool = False
    json_default: Any = _UNSET
    nested_cls: type[Any] | None = None
    decoder: Callable[[JSONObject, str], Any] | None = None
    encoder: Callable[[Any], JSONValue] | None = None


def _codec_field(
    kind: Literal["int", "real", "str", "bool", "nested", "custom"],
    *,
    default: Any = MISSING,
    json_default: Any = _UNSET,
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
        json_default=json_default, nested_cls=nested_cls, decoder=decoder, encoder=encoder,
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
        has_default = spec.json_default is not _UNSET or f.default is not MISSING
        default_val: Any = (
            spec.json_default if spec.json_default is not _UNSET
            else (f.default if f.default is not MISSING else None)
        )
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
                kwargs[f.name] = _optional_integer(raw, key, minimum=minimum)
            else:
                kwargs[f.name] = integer(raw, key, default_val if has_default else None, minimum=minimum)
        elif spec.kind == "real":
            minimum_f = 0.0 if spec.minimum is None else float(spec.minimum)
            if spec.optional:
                kwargs[f.name] = real(raw, key, minimum=minimum_f) if raw.get(key) is not None else None
            else:
                kwargs[f.name] = real(raw, key, default_val if has_default else None, minimum=minimum_f)
        elif spec.kind == "str":
            if spec.optional:
                kwargs[f.name] = string(raw, key) if raw.get(key) is not None else None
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
        if spec.optional and value is None:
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
    act_boss_heads: int = _codec_field("int", default=3, minimum=3, omit_default=True)
    domain_readouts: bool = _codec_field("bool", default=False, omit_default=True)

    def __post_init__(self) -> None:
        if type(self.layers) is not int or self.layers < 1:
            raise ValueError("critic.layers must be an integer of at least 1")
        if type(self.readout_layers) is not int or self.readout_layers < 0:
            raise ValueError("critic.readoutLayers must be an integer of at least 0")
        if type(self.act_boss_heads) is not int or self.act_boss_heads not in (3, 4):
            raise ValueError("critic.actBossHeads must be 3 or 4")
        if not isinstance(self.domain_readouts, bool):
            raise ValueError("critic.domainReadouts must be a boolean")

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

    def __post_init__(self) -> None:
        expanded = _expand_layer_letters(self.layers, field_name="sceneExperts.layers")
        if not fullmatch(r"[A-Z]+", expanded) or len(set(expanded)) != len(expanded):
            raise ValueError(
                "sceneExperts.layers must contain distinct uppercase layer letters or ranges such as [A-H]"
            )
        object.__setattr__(self, "layers", expanded)
        if type(self.expert_width) is not int or self.expert_width < 1:
            raise ValueError("sceneExperts.expertWidth must be an integer of at least 1")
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


def _decode_precision(raw: JSONObject, key: str) -> Precision:
    value = string(raw, key, "float32")
    if value not in ("float32", "bfloat16"):
        raise ValueError("Unsupported model precision")
    return value


@dataclass(frozen=True, slots=True)
class ModelConfig:
    width: int = _codec_field("int")
    heads: int = _codec_field("int")
    scene_schedule: str = _codec_field("str", key="sceneLayers")
    precision: Precision = _codec_field("custom", default="float32", decoder=_decode_precision)
    critic: CriticConfig = _codec_field("nested", default=CriticConfig(), nested_cls=CriticConfig)
    character_experts: CharacterExpertsConfig | None = _codec_field(
        "nested", default=None, optional=True, nested_cls=CharacterExpertsConfig,
    )
    scene_experts: SceneExpertsConfig | None = _codec_field(
        "nested", default=None, optional=True, nested_cls=SceneExpertsConfig,
    )
    scene_action_heads: bool = _codec_field("bool", default=False, omit_default=True)
    noncombat_map_depth: int = _codec_field("int", default=DEFAULT_NONCOMBAT_MAP_DEPTH, minimum=0)
    logit_softcap: float | None = _codec_field("real", default=None, optional=True)

    def __post_init__(self) -> None:
        actor, successor = parse_scene_schedule(self.scene_schedule)
        object.__setattr__(self, "scene_schedule", f"{actor} | {successor}" if successor else actor)
        if self.width % self.heads or self.width * 6 > 2**31 - 1:
            raise ValueError("Invalid model width or number of attention heads")
        if self.precision not in ("float32", "bfloat16"):
            raise ValueError("Unsupported model precision")
        if self.precision == "bfloat16" and self.width // self.heads not in range(8, 65, 8):
            raise ValueError("BF16 attention requires a head width in 8, 16, …, 64")
        if self.character_experts is not None and not set(self.character_experts.layers) <= set(actor):
            raise ValueError("characterExperts.layers must be a subset of actor sceneLayers before '|'")
        if self.scene_experts is not None and not set(self.scene_experts.layers) <= set(actor):
            raise ValueError("sceneExperts.layers must be a subset of actor sceneLayers before '|'")
        if not isinstance(self.scene_action_heads, bool):
            raise ValueError("sceneActionHeads must be a boolean")
        if type(self.noncombat_map_depth) is not int or self.noncombat_map_depth < 0 or self.noncombat_map_depth > 2**31 - 1:
            raise ValueError("noncombatMapDepth must be a nonnegative int32")
        if self.logit_softcap is not None and (
            isinstance(self.logit_softcap, bool) or not isfinite(self.logit_softcap) or self.logit_softcap <= 0
        ):
            raise ValueError("logitSoftcap must be a positive finite number")

    @property
    def scene_layers(self) -> int:
        return len(self.actor_scene_layers)

    @property
    def actor_scene_layers(self) -> str:
        return self.scene_schedule.partition(" | ")[0]

    @property
    def successor_scene_layers(self) -> str:
        return self.scene_schedule.partition(" | ")[2]

    @property
    def has_successor_head(self) -> bool:
        return bool(self.successor_scene_layers)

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
        schedule = string(fields, "learningRateSchedule", "constant")
        if schedule not in ("constant", "linear", "cosine"):
            raise ValueError("learningRateSchedule must be constant, linear or cosine")
        decay_updates = _optional_integer(fields, "decayUpdates") if fields.get("decayUpdates") is not None else None
        min_ratio = (
            real(fields, "minLearningRateRatio")
            if fields.get("minLearningRateRatio") is not None
            else (0.0 if schedule != "constant" else None)
        )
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


def _decode_role_exploration_fraction(raw: JSONObject, key: str) -> float | None:
    if key not in raw:
        return 0.25
    if raw[key] is None:
        return None
    return real(raw, key)


@dataclass(frozen=True, slots=True)
class CurriculumConfig:
    max_ascension: int = _codec_field("int", json_default=10, minimum=0)
    promotion_win_rate: float = _codec_field("real")
    retention_fraction: float = _codec_field("real", json_default=0.25)
    frontier_min_fraction: float = _codec_field("real", json_default=0.5)
    consecutive_passes: int = _codec_field("int", json_default=2, minimum=1)
    role_exploration_fraction: float | None = _codec_field(
        "custom", default=0.25, decoder=_decode_role_exploration_fraction,
    )
    frontier_preview_fraction: float = _codec_field("real", default=0.0, minimum=0.0, omit_default=True)

    def __post_init__(self) -> None:
        if not 0 < self.promotion_win_rate <= 1:
            raise ValueError("curriculum.promotionWinRate must be in (0, 1]")
        if not 0 < self.retention_fraction < 1:
            raise ValueError("curriculum.retentionFraction must be in (0, 1)")
        if not 0 < self.frontier_min_fraction < 1:
            raise ValueError("curriculum.frontierMinFraction must be in (0, 1)")
        if Fraction(str(self.frontier_min_fraction)) + Fraction(str(self.retention_fraction)) > 1:
            raise ValueError("curriculum.frontierMinFraction and retentionFraction must sum to at most 1")
        if self.role_exploration_fraction is not None and not 0 < self.role_exploration_fraction <= 1:
            raise ValueError("curriculum.roleExplorationFraction must be in (0, 1]")
        if not 0 <= self.frontier_preview_fraction <= 0.5:
            raise ValueError("curriculum.frontierPreviewFraction must be in [0, 0.5]")

    @classmethod
    def from_json(cls, fields: JSONObject, initial_ascension: int) -> CurriculumConfig:
        cfg = _decode_dataclass(cls, fields, reject_unknown=True, label="curriculum")
        if not initial_ascension <= cfg.max_ascension <= 10:
            raise ValueError("curriculum.maxAscension must be in 0..10 and at least the initial ascension")
        return cfg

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


_TRAINING_CONFIG_FIELDS = frozenset({
    "rounds", "groupsPerRound", "groupSize", "trainingSeed",
    "checkpointEveryRounds", "checkpointArchiveEveryRounds",
    "rolloutCharacters", "curriculum",
    "rolloutConcurrency", "rolloutBatchSize", "rolloutBatchWorkLimit",
    "trainingMemoryBudgetMiB",
    "learningRate", "criticLearningRateMultiplier", "weightDecay",
    "maxGradNorm", "criticMaxGradNorm", "criticTrunkGradScale",
    "learningRateSchedule", "warmupUpdates", "decayUpdates", "minLearningRateRatio",
    "adaptiveLr", "pureVictory",
    "combatPolicyShare", "adaptiveEntropy",
    "criticLambda", "combatLambda", "combatTerminalMix",
    "differenceGradCap", "differenceMinColdStartRounds", "differenceAnnealRounds",
    "ppoEpochs", "targetKl",
    "engine", "evaluation",
})


_ADAPTIVE_LR_CONFIG_KEYS = frozenset({
    "enabled",
    "desiredKl",
    "klLowRatio",
    "klHighRatio",
    "scaleUp",
    "scaleDown",
    "minLrRatio",
    "maxLrRatio",
    "plateauPatience",
    "plateauMinDelta",
    "plateauLrDecay",
    "plateauKlDecay",
    "klEmaDecay",
})


@dataclass(frozen=True, slots=True)
class AdaptiveLrConfig:
    enabled: bool = True
    desired_kl: float = 0.004
    kl_low_ratio: float = 0.5
    kl_high_ratio: float = 2.0
    scale_up: float = 1.05
    scale_down: float = 0.90
    min_lr_ratio: float = 0.15
    max_lr_ratio: float = 2.0
    plateau_patience: int = 5
    plateau_min_delta: float = 0.005
    plateau_lr_decay: float = 0.70
    plateau_kl_decay: float = 0.75
    kl_ema_decay: float = 0.80

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError("adaptiveLr.enabled must be a boolean")
        if isinstance(self.desired_kl, bool) or not isfinite(self.desired_kl) or self.desired_kl <= 0.0:
            raise ValueError("adaptiveLr.desiredKl must be a positive finite number")
        if isinstance(self.kl_low_ratio, bool) or not isfinite(self.kl_low_ratio) or self.kl_low_ratio <= 0.0:
            raise ValueError("adaptiveLr.klLowRatio must be a positive finite number")
        if (
            isinstance(self.kl_high_ratio, bool)
            or not isfinite(self.kl_high_ratio)
            or self.kl_high_ratio <= self.kl_low_ratio
        ):
            raise ValueError("adaptiveLr.klHighRatio must be finite and greater than klLowRatio")
        if isinstance(self.scale_up, bool) or not isfinite(self.scale_up) or self.scale_up <= 1.0:
            raise ValueError("adaptiveLr.scaleUp must be finite and greater than 1.0")
        if isinstance(self.scale_down, bool) or not isfinite(self.scale_down) or not (0.0 < self.scale_down < 1.0):
            raise ValueError("adaptiveLr.scaleDown must be in (0, 1)")
        if (
            isinstance(self.min_lr_ratio, bool)
            or not isfinite(self.min_lr_ratio)
            or not (0.0 < self.min_lr_ratio <= 1.0)
        ):
            raise ValueError("adaptiveLr.minLrRatio must be in (0, 1]")
        if (
            isinstance(self.max_lr_ratio, bool)
            or not isfinite(self.max_lr_ratio)
            or self.max_lr_ratio < 1.0
        ):
            raise ValueError("adaptiveLr.maxLrRatio must be finite and at least 1.0")
        if type(self.plateau_patience) is not int or self.plateau_patience < 1:
            raise ValueError("adaptiveLr.plateauPatience must be an integer of at least 1")
        if (
            isinstance(self.plateau_min_delta, bool)
            or not isfinite(self.plateau_min_delta)
            or self.plateau_min_delta < 0.0
        ):
            raise ValueError("adaptiveLr.plateauMinDelta must be a finite nonnegative number")
        if (
            isinstance(self.plateau_lr_decay, bool)
            or not isfinite(self.plateau_lr_decay)
            or not (0.0 < self.plateau_lr_decay < 1.0)
        ):
            raise ValueError("adaptiveLr.plateauLrDecay must be in (0, 1)")
        if (
            isinstance(self.plateau_kl_decay, bool)
            or not isfinite(self.plateau_kl_decay)
            or not (0.0 < self.plateau_kl_decay <= 1.0)
        ):
            raise ValueError("adaptiveLr.plateauKlDecay must be in (0, 1]")
        if (
            isinstance(self.kl_ema_decay, bool)
            or not isfinite(self.kl_ema_decay)
            or not (0.0 <= self.kl_ema_decay < 1.0)
        ):
            raise ValueError("adaptiveLr.klEmaDecay must be in [0, 1)")

    @classmethod
    def from_json(cls, fields: JSONObject) -> Self:
        unknown = sorted(set(fields) - _ADAPTIVE_LR_CONFIG_KEYS)
        if unknown:
            raise ValueError(f"Unknown adaptiveLr config keys: {', '.join(unknown)}")
        defaults = cls()
        return cls(
            enabled=flag(fields, "enabled", defaults.enabled),
            desired_kl=real(fields, "desiredKl", defaults.desired_kl),
            kl_low_ratio=real(fields, "klLowRatio", defaults.kl_low_ratio),
            kl_high_ratio=real(fields, "klHighRatio", defaults.kl_high_ratio),
            scale_up=real(fields, "scaleUp", defaults.scale_up),
            scale_down=real(fields, "scaleDown", defaults.scale_down),
            min_lr_ratio=real(fields, "minLrRatio", defaults.min_lr_ratio),
            max_lr_ratio=real(fields, "maxLrRatio", defaults.max_lr_ratio),
            plateau_patience=integer(fields, "plateauPatience", defaults.plateau_patience, minimum=1),
            plateau_min_delta=real(fields, "plateauMinDelta", defaults.plateau_min_delta),
            plateau_lr_decay=real(fields, "plateauLrDecay", defaults.plateau_lr_decay),
            plateau_kl_decay=real(fields, "plateauKlDecay", defaults.plateau_kl_decay),
            kl_ema_decay=real(fields, "klEmaDecay", defaults.kl_ema_decay),
        )

    def to_json(self) -> JSONObject:
        return {
            "enabled": self.enabled,
            "desiredKl": self.desired_kl,
            "klLowRatio": self.kl_low_ratio,
            "klHighRatio": self.kl_high_ratio,
            "scaleUp": self.scale_up,
            "scaleDown": self.scale_down,
            "minLrRatio": self.min_lr_ratio,
            "maxLrRatio": self.max_lr_ratio,
            "plateauPatience": self.plateau_patience,
            "plateauMinDelta": self.plateau_min_delta,
            "plateauLrDecay": self.plateau_lr_decay,
            "plateauKlDecay": self.plateau_kl_decay,
            "klEmaDecay": self.kl_ema_decay,
        }


def _decode_adaptive_lr(raw: JSONValue) -> AdaptiveLrConfig | None:
    if raw is None or raw is False:
        return None
    if raw is True:
        return AdaptiveLrConfig()
    if isinstance(raw, dict):
        return AdaptiveLrConfig.from_json(raw)
    raise ValueError("adaptiveLr must be a boolean or an object")


_ADAPTIVE_ENTROPY_CONFIG_KEYS = frozenset({"combatTarget", "betweenCombatTarget"})


def _finite_number(value: JSONValue, key: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
        raise ValueError(f"{key} must be a finite number")
    return float(value)


def _decode_entropy_target(
    fields: JSONObject,
    key: str,
    *,
    default_target: float,
    default_min: float | None,
) -> tuple[float, float | None]:
    if key not in fields:
        return default_target, default_min
    raw = fields[key]
    if isinstance(raw, list):
        if len(raw) != 2:
            raise ValueError(f"{key} must be a number in (0, 1) or a 2-element [start, min] list")
        return _finite_number(raw[0], f"{key}[0]"), _finite_number(raw[1], f"{key}[1]")
    return _finite_number(raw, key), None


@dataclass(frozen=True, slots=True)
class AdaptiveEntropyConfig:
    combat_target: float = 0.40
    between_combat_target: float = 0.35
    combat_target_min: float | None = 0.22
    between_combat_target_min: float | None = 0.20

    def __post_init__(self) -> None:
        for name, value in (
            ("combat_target", self.combat_target),
            ("between_combat_target", self.between_combat_target),
        ):
            if isinstance(value, bool) or not isfinite(value) or not (0.0 < value < 1.0):
                raise ValueError(f"{name} must be in (0, 1)")
        for name, low, high in (
            ("combat_target_min", self.combat_target_min, self.combat_target),
            ("between_combat_target_min", self.between_combat_target_min, self.between_combat_target),
        ):
            if low is not None and (isinstance(low, bool) or not isfinite(low) or not (0.0 < low <= high)):
                raise ValueError(f"{name} must be in (0, {high}]")

    def effective_targets(self, cooldown_progress: float = 0.0) -> tuple[float, float]:
        if isinstance(cooldown_progress, bool) or not isfinite(cooldown_progress):
            raise ValueError("cooldown_progress must be a finite number")
        progress = min(max(float(cooldown_progress), 0.0), 1.0)
        combat_low = self.combat_target if self.combat_target_min is None else self.combat_target_min
        between_low = (
            self.between_combat_target
            if self.between_combat_target_min is None
            else self.between_combat_target_min
        )
        return (
            self.combat_target + progress * (combat_low - self.combat_target),
            self.between_combat_target + progress * (between_low - self.between_combat_target),
        )

    @classmethod
    def from_json(cls, fields: JSONObject) -> Self:
        unknown = sorted(set(fields) - _ADAPTIVE_ENTROPY_CONFIG_KEYS)
        if unknown:
            raise ValueError(f"Unknown adaptive entropy config keys: {', '.join(unknown)}")
        defaults = cls()
        combat_target, combat_min = _decode_entropy_target(
            fields,
            "combatTarget",
            default_target=defaults.combat_target,
            default_min=defaults.combat_target_min,
        )
        between_target, between_min = _decode_entropy_target(
            fields,
            "betweenCombatTarget",
            default_target=defaults.between_combat_target,
            default_min=defaults.between_combat_target_min,
        )
        return cls(
            combat_target=combat_target,
            between_combat_target=between_target,
            combat_target_min=combat_min,
            between_combat_target_min=between_min,
        )

    def to_json(self) -> JSONObject:
        combat_val: JSONValue = (
            self.combat_target
            if self.combat_target_min is None
            else [self.combat_target, self.combat_target_min]
        )
        between_val: JSONValue = (
            self.between_combat_target
            if self.between_combat_target_min is None
            else [self.between_combat_target, self.between_combat_target_min]
        )
        return {
            "combatTarget": combat_val,
            "betweenCombatTarget": between_val,
        }


class RLOOError(ValueError):
    """A trajectory, option, or model result fails the synchronous update contract."""


@dataclass(frozen=True, slots=True)
class RLOOOptions:
    critic_lambda: float | None = 0.985
    combat_lambda: float | None = 0.985
    combat_terminal_mix: float = 0.0
    combat_policy_share: float = 0.65
    max_grad_norm: float | None = DEFAULT_MAX_GRAD_NORM
    critic_max_grad_norm: float = DEFAULT_CRITIC_MAX_GRAD_NORM
    critic_trunk_grad_scale: float = DEFAULT_CRITIC_TRUNK_GRAD_SCALE
    difference_grad_cap: float = 0.2
    difference_min_cold_start_rounds: int | None = 128
    difference_anneal_rounds: int = 256
    adaptive_entropy: AdaptiveEntropyConfig | None = None
    adaptive_lr: AdaptiveLrConfig | None = None
    pure_victory: bool = False
    ppo_epochs: int = 1
    target_kl: float | None = None
    progress_betas: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    combat_entropy_weight: float = 0.0
    between_combat_entropy_weight: float = 0.0
    behavior_log_probability_tolerance: float = DEFAULT_BEHAVIOR_LOG_PROBABILITY_TOLERANCE
    scene_encoder_ema_decay: float = DEFAULT_SCENE_ENCODER_EMA_DECAY
    difference_conflict_threshold: float = DEFAULT_DIFFERENCE_CONFLICT_THRESHOLD
    advantage_norm_floor: float | None = DEFAULT_ADVANTAGE_NORM_FLOOR
    ppo_clip_eps: float = DEFAULT_PPO_CLIP_EPS
    efficiency_penalty: float = DEFAULT_EFFICIENCY_PENALTY

    def __post_init__(self) -> None:
        if not 0 <= self.scene_encoder_ema_decay < 1:
            raise RLOOError("Scene encoder EMA decay must be in [0, 1)")
        if any(not isfinite(value) or not 0 <= value <= _FLOAT32_MAX for value in (
            self.behavior_log_probability_tolerance,
            self.combat_entropy_weight, self.between_combat_entropy_weight,
        )):
            raise RLOOError("Invalid RLOO loss, entropy, or behavior tolerance")
        if not isfinite(self.combat_policy_share) or not 0.0 <= self.combat_policy_share <= 1.0:
            raise RLOOError("combatPolicyShare must be in [0, 1]")
        if self.critic_lambda is not None and (
            isinstance(self.critic_lambda, bool)
            or not isfinite(self.critic_lambda)
            or not 0 <= self.critic_lambda <= 1
        ):
            raise RLOOError("criticLambda must be in [0, 1]")
        if not isfinite(self.difference_grad_cap) or not 0 <= self.difference_grad_cap <= _FLOAT32_MAX:
            raise RLOOError("differenceGradCap must be finite and nonnegative")
        if self.difference_min_cold_start_rounds is not None and (
            type(self.difference_min_cold_start_rounds) is not int or self.difference_min_cold_start_rounds < 0
        ):
            raise RLOOError("differenceMinColdStartRounds must be a nonnegative integer")
        if type(self.difference_anneal_rounds) is not int or self.difference_anneal_rounds < 1:
            raise RLOOError("differenceAnnealRounds must be an integer >= 1")
        if not isfinite(self.difference_conflict_threshold) or not 0.0 <= self.difference_conflict_threshold <= 1.0:
            raise RLOOError("differenceConflictThreshold must be in [0, 1]")
        if len(self.progress_betas) != 4 or any(
            not isfinite(b) or not 0.0 <= b <= 1.0 for b in self.progress_betas
        ):
            raise RLOOError("progress_betas must be a 4-tuple of numbers in [0, 1]")
        if self.combat_lambda is not None and (
            isinstance(self.combat_lambda, bool)
            or not isfinite(self.combat_lambda)
            or not 0 <= self.combat_lambda <= 1
        ):
            raise RLOOError("combatLambda must be in [0, 1]")
        if not isfinite(self.combat_terminal_mix) or not 0.0 <= self.combat_terminal_mix <= 1.0:
            raise RLOOError("combatTerminalMix must be in [0, 1]")
        if not isinstance(self.pure_victory, bool):
            raise RLOOError("pureVictory must be a boolean")
        if self.max_grad_norm is not None and (not isfinite(self.max_grad_norm) or self.max_grad_norm <= 0):
            raise RLOOError("maxGradNorm must be positive and finite")
        if not isfinite(self.critic_max_grad_norm) or self.critic_max_grad_norm <= 0:
            raise RLOOError("criticMaxGradNorm must be positive and finite")
        if not 0 <= self.critic_trunk_grad_scale <= _FLOAT32_MAX:
            raise RLOOError("criticTrunkGradScale must be finite and nonnegative")
        if self.advantage_norm_floor is not None and (
            not isfinite(self.advantage_norm_floor) or self.advantage_norm_floor <= 0
        ):
            raise RLOOError("advantageNormFloor must be positive and finite")
        if not isfinite(self.ppo_clip_eps) or self.ppo_clip_eps <= 0:
            raise RLOOError("ppoClipEps must be positive and finite")
        if type(self.ppo_epochs) is not int or self.ppo_epochs < 1:
            raise RLOOError("ppoEpochs must be an integer >= 1")
        if self.target_kl is not None and (not isfinite(self.target_kl) or self.target_kl <= 0):
            raise RLOOError("targetKl must be positive and finite")
        if not isfinite(self.efficiency_penalty) or not 0.0 <= self.efficiency_penalty <= 0.2:
            raise RLOOError("efficiencyPenalty must be in [0, 0.2]")

    @property
    def difference_enabled(self) -> bool:
        return self.difference_grad_cap > 0

    @property
    def entropy_enabled(self) -> bool:
        return self.combat_entropy_weight > 0 or self.between_combat_entropy_weight > 0

    @classmethod
    def from_config(cls, fields: JSONObject) -> RLOOOptions:
        raw_ae = fields.get("adaptiveEntropy")
        adaptive_entropy = (
            AdaptiveEntropyConfig.from_json(json_object(raw_ae, "adaptiveEntropy"))
            if raw_ae is not None
            else None
        )
        adaptive_lr = _decode_adaptive_lr(fields.get("adaptiveLr"))
        if "criticLambda" not in fields:
            critic_lambda: float | None = 0.985
        elif fields["criticLambda"] is None:
            critic_lambda = None
        else:
            critic_lambda = real(fields, "criticLambda")
        if "combatLambda" not in fields:
            combat_lambda: float | None = 0.985
        elif fields["combatLambda"] is None:
            combat_lambda = None
        else:
            combat_lambda = real(fields, "combatLambda")
        if "differenceMinColdStartRounds" not in fields:
            min_cold_start: int | None = 128
        elif fields["differenceMinColdStartRounds"] is None:
            min_cold_start = None
        else:
            min_cold_start = integer(fields, "differenceMinColdStartRounds", minimum=0)
        return cls(
            critic_lambda=critic_lambda,
            combat_lambda=combat_lambda,
            combat_terminal_mix=real(fields, "combatTerminalMix", 0.0),
            combat_policy_share=real(fields, "combatPolicyShare", 0.65),
            max_grad_norm=real(fields, "maxGradNorm", DEFAULT_MAX_GRAD_NORM),
            critic_max_grad_norm=real(fields, "criticMaxGradNorm", DEFAULT_CRITIC_MAX_GRAD_NORM),
            critic_trunk_grad_scale=real(fields, "criticTrunkGradScale", DEFAULT_CRITIC_TRUNK_GRAD_SCALE),
            difference_grad_cap=real(fields, "differenceGradCap", 0.2),
            difference_min_cold_start_rounds=min_cold_start,
            difference_anneal_rounds=integer(fields, "differenceAnnealRounds", 256, minimum=1),
            adaptive_entropy=adaptive_entropy,
            adaptive_lr=adaptive_lr,
            pure_victory=flag(fields, "pureVictory", False),
            ppo_epochs=integer(fields, "ppoEpochs", 1, minimum=1),
            target_kl=real(fields, "targetKl") if fields.get("targetKl") is not None else None,
        )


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
    curriculum: CurriculumConfig | None
    rloo_options: RLOOOptions
    checkpoint_every_rounds: int | None = None
    checkpoint_archive_every_rounds: int = 512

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
        if self.curriculum is not None and self.evaluation is None:
            raise ValueError("curriculum requires a configured evaluation")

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
        checkpoint_every_rounds = (
            integer(fields, "checkpointEveryRounds", minimum=0)
            if fields.get("checkpointEveryRounds") is not None
            else None
        )
        checkpoint_archive_every_rounds = integer(fields, "checkpointArchiveEveryRounds", 512, minimum=0)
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
        curriculum = None
        if (curriculum_fields := fields.get("curriculum")) is not None:
            if evaluation is None:
                raise ValueError("curriculum requires a configured evaluation")
            curriculum = CurriculumConfig.from_json(
                json_object(curriculum_fields, "curriculum"), engine.ascension or 0,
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
            curriculum=curriculum,
            rloo_options=rloo_options,
            checkpoint_every_rounds=checkpoint_every_rounds,
            checkpoint_archive_every_rounds=checkpoint_archive_every_rounds,
        )

    @property
    def rollout_concurrency(self) -> int:
        return self.rollout.concurrency

    @property
    def engine_ascension(self) -> int | None:
        return self.engine.ascension

    @property
    def adaptive_lr(self) -> AdaptiveLrConfig | None:
        return self.rloo_options.adaptive_lr

    def optimizer_configuration(self) -> JSONObject:
        return self.optimizer.to_json()


def validate_rl_training_config(model_config: ModelConfig, configuration: TrainingConfig) -> None:
    """Validate static compatibility between model architecture and RL training options before collector startup."""
    if model_config.critic.act_boss_heads != 4:
        raise RLOOError(
            "RL training requires a 4-head V3 critic (critic.actBossHeads=4); "
            "3-head V2 models only support read-only inference or frozen distillation teacher "
            "via 'autospire distill --teacher'"
        )
    if model_config.scene_experts is not None and set(model_config.scene_experts.scenes) != _KNOWN_SCENES:
        missing = ", ".join(s for s in DEFAULT_SCENE_EXPERT_SCENES if s not in model_config.scene_experts.scenes)
        raise RLOOError(
            f"sceneExperts.scenes must cover all 4 scenes {DEFAULT_SCENE_EXPERT_SCENES}; missing: {missing}"
        )
    if not model_config.has_successor_head and configuration.rloo_options.difference_enabled:
        raise RLOOError(
            "Cannot train with differenceGradCap > 0 on a model without a SuccessorHead (set differenceGradCap: 0)"
        )
    if model_config.character_experts is not None:
        expert_characters = {normalize_character_name(name) for name in model_config.character_experts.characters}
        missing_characters = [
            name for name in configuration.rollout_characters
            if normalize_character_name(name) not in expert_characters
        ]
        if missing_characters:
            raise ValueError(
                f"model.characterExperts.characters is missing rollout characters: {', '.join(missing_characters)}"
            )
