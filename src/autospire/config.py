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
from typing import TYPE_CHECKING, Any, Literal, TypeGuard, cast

from autospire.json_types import JSONObject, JSONValue, json_object, load_json

if TYPE_CHECKING:
    from autospire.training.rloo_math import RLOOOptions

type Precision = Literal["float32", "bfloat16"]
type LearningRateSchedule = Literal["constant", "linear", "cosine"]

PROJECT_CONFIG = Path("configs/autospire.yaml")
DEFAULT_MAX_GRAD_NORM = 3.0
DEFAULT_CRITIC_MAX_GRAD_NORM = 1.5
DEFAULT_CRITIC_TRUNK_GRAD_SCALE = 0.5
DEFAULT_TRAINING_MEMORY_BUDGET_MIB = 12_288
DEFAULT_ROLLOUT_BATCH_WAIT_MS = 2
DEFAULT_ROLLOUT_BATCH_WORK_LIMIT = 65_536
DEFAULT_CRITIC_LAYERS = 4
DEFAULT_NONCOMBAT_MAP_DEPTH = 5
MIN_ADAM_EPSILON = float.fromhex("0x1p-126")
_FLOAT32_MAX = float.fromhex("0x1.fffffep127")
DEFAULT_CHARACTER_EXPERT_CHARACTERS = ("Ironclad", "Silent", "Defect", "Regent", "Necrobinder", "Fool")
_PLAYABLE_CHARACTERS = frozenset(DEFAULT_CHARACTER_EXPERT_CHARACTERS)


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


def scene_feed_forward_width(width: int, requested: int | None) -> int:
    if requested is not None:
        return requested
    tile = 32 if width % 32 == 0 else 1
    return tile * round(8 * width / (3 * tile))


def parse_scene_schedule(schedule: str) -> tuple[str, str]:
    expanded = _expand_layer_letters(schedule, field_name="sceneLayers")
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
    readout_hidden_width: int | None = _codec_field("int", default=None, optional=True, minimum=1)
    readout_layers: int = _codec_field("int", default=1, minimum=0, omit_default=True)

    def __post_init__(self) -> None:
        if type(self.layers) is not int or self.layers < 1:
            raise ValueError("critic.layers must be an integer of at least 1")

    @classmethod
    def from_json(cls, fields: JSONObject) -> CriticConfig:
        return _decode_dataclass(cls, fields)

    def to_json(self) -> JSONObject:
        return _encode_dataclass(self)


def _decode_expert_characters(raw: JSONObject, key: str) -> tuple[str, ...]:
    raw_characters = raw.get(key)
    if raw_characters is None:
        return DEFAULT_CHARACTER_EXPERT_CHARACTERS
    if not isinstance(raw_characters, list) or not all(isinstance(item, str) for item in raw_characters):
        raise ValueError("characterExperts.characters must be a list of character names")
    return tuple(cast(list[str], raw_characters))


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


def _decode_optional_sections(raw: JSONObject, key: str) -> tuple[str, ...] | None:
    value = raw.get(key)
    if value is None:
        return None
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"sceneVisibility.{key} must be a list of section names")
    return tuple(cast(list[str], value))


@dataclass(frozen=True, slots=True)
class SceneVisibilityConfig:
    combat_hidden_sections: tuple[str, ...] | None = _codec_field(
        "custom", default=None, optional=True,
        decoder=_decode_optional_sections, encoder=lambda vals: list[JSONValue](vals),
    )
    noncombat_hidden_sections: tuple[str, ...] | None = _codec_field(
        "custom", default=None, optional=True,
        decoder=_decode_optional_sections, encoder=lambda vals: list[JSONValue](vals),
    )
    combat_cold_sections: tuple[str, ...] | None = _codec_field(
        "custom", default=None, optional=True,
        decoder=_decode_optional_sections, encoder=lambda vals: list[JSONValue](vals),
    )
    noncombat_cold_sections: tuple[str, ...] | None = _codec_field(
        "custom", default=None, optional=True,
        decoder=_decode_optional_sections, encoder=lambda vals: list[JSONValue](vals),
    )
    count_fold_sections: tuple[str, ...] | None = _codec_field(
        "custom", default=None, optional=True,
        decoder=_decode_optional_sections, encoder=lambda vals: list[JSONValue](vals),
    )

    def __post_init__(self) -> None:
        from autospire.representation.scene_schema import SECTIONS

        valid_sections = frozenset(SECTIONS)
        for field_name in (
            "combat_hidden_sections",
            "noncombat_hidden_sections",
            "combat_cold_sections",
            "noncombat_cold_sections",
            "count_fold_sections",
        ):
            sections = getattr(self, field_name)
            if sections is None:
                continue
            for section in sections:
                if not isinstance(section, str) or section not in valid_sections:
                    raise ValueError(
                        f"sceneVisibility.{_to_camel(field_name)} contains unknown section {section!r}"
                    )

    def to_vocab_override(self) -> dict[str, list[str]] | None:
        override: dict[str, list[str]] = {}
        for field_name in (
            "combat_hidden_sections",
            "noncombat_hidden_sections",
            "combat_cold_sections",
            "noncombat_cold_sections",
            "count_fold_sections",
        ):
            sections = getattr(self, field_name)
            if sections is not None:
                override[field_name] = list(sections)
        return override or None

    @classmethod
    def from_json(cls, fields: JSONObject) -> SceneVisibilityConfig:
        return _decode_dataclass(cls, fields, reject_unknown=True, label="sceneVisibility")

    def to_json(self) -> JSONObject:
        return _encode_dataclass(self)


def _decode_precision(raw: JSONObject, key: str) -> Precision:
    value = string(raw, key, "float32")
    if value not in ("float32", "bfloat16"):
        raise ValueError("Unsupported model precision")
    return value


def _decode_optional_precision(raw: JSONObject, key: str) -> Precision | None:
    value = raw.get(key)
    if value is None:
        return None
    if value not in ("float32", "bfloat16"):
        raise ValueError(f"{key} must be float32 or bfloat16")
    return cast(Precision, value)


@dataclass(frozen=True, slots=True)
class ModelConfig:
    width: int = _codec_field("int")
    heads: int = _codec_field("int")
    scene_schedule: str = _codec_field("str", key="sceneLayers")
    precision: Precision = _codec_field("custom", default="float32", decoder=_decode_precision)
    feed_forward_width: int | None = _codec_field("int", default=None, optional=True)
    critic: CriticConfig = _codec_field("nested", default=CriticConfig(), nested_cls=CriticConfig)
    character_experts: CharacterExpertsConfig | None = _codec_field(
        "nested", default=None, optional=True, nested_cls=CharacterExpertsConfig,
    )
    embedding_width: int | None = _codec_field("int", default=None, optional=True)
    embedding_precision: Precision | None = _codec_field(
        "custom", default=None, optional=True, decoder=_decode_optional_precision,
    )
    noncombat_map_depth: int = _codec_field("int", default=DEFAULT_NONCOMBAT_MAP_DEPTH, minimum=0)
    logit_softcap: float | None = _codec_field("real", default=None, optional=True)
    scene_visibility: SceneVisibilityConfig | None = _codec_field(
        "nested", default=None, optional=True, nested_cls=SceneVisibilityConfig,
    )

    def __post_init__(self) -> None:
        actor, successor = parse_scene_schedule(self.scene_schedule)
        object.__setattr__(self, "scene_schedule", f"{actor} | {successor}")
        if self.width % self.heads or self.width * 6 > 2**31 - 1:
            raise ValueError("Invalid model width or number of attention heads")
        if self.precision not in ("float32", "bfloat16"):
            raise ValueError("Unsupported model precision")
        if self.precision == "bfloat16" and self.width // self.heads not in range(8, 65, 8):
            raise ValueError("BF16 attention requires a head width in 8, 16, …, 64")
        if self.character_experts is not None and not set(self.character_experts.layers) <= set(actor):
            raise ValueError("characterExperts.layers must be a subset of actor sceneLayers before '|'")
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
        return _decode_dataclass(cls, fields)

    def to_json(self) -> JSONObject:
        return _encode_dataclass(self)


def _decode_eval_seeds(raw: JSONObject, key: str) -> tuple[str, ...]:
    raw_seeds: JSONValue = raw.get(key)
    if isinstance(raw_seeds, dict):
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
        return _decode_dataclass(cls, fields)

    def to_json(self) -> JSONObject:
        return _encode_dataclass(self)


@dataclass(frozen=True, slots=True)
class OptimizerConfig:
    learning_rate: float
    beta1: float = 0.9
    beta2: float = 0.999
    epsilon: float = 1e-8
    weight_decay: float = 0.01
    momentum: float = 0.95
    nesterov: bool = True
    ns_steps: int = 5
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
        for beta in (self.beta1, self.beta2):
            if isinstance(beta, bool) or not isfinite(beta) or not 0 <= beta < 1:
                raise ValueError("adamBetas must contain two numbers in [0, 1)")
        if (
            isinstance(self.epsilon, bool)
            or not isfinite(self.epsilon)
            or not MIN_ADAM_EPSILON <= self.epsilon <= _FLOAT32_MAX
        ):
            raise ValueError("adamEpsilon must be at least the smallest positive normal FP32 value")
        if isinstance(self.weight_decay, bool) or not isfinite(self.weight_decay) or not 0 <= self.weight_decay <= _FLOAT32_MAX:
            raise ValueError("weightDecay must be a finite nonnegative FP32 number")
        if isinstance(self.momentum, bool) or not isfinite(self.momentum) or not 0 <= self.momentum < 1:
            raise ValueError("muonMomentum must be in [0, 1)")
        if not isinstance(self.nesterov, bool):
            raise ValueError("muonNesterov must be a boolean")
        if type(self.ns_steps) is not int or self.ns_steps < 1:
            raise ValueError("muonNsSteps must be an integer of at least 1")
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
        raw_betas = fields.get("adamBetas")
        if raw_betas is None:
            beta1, beta2 = 0.9, 0.999
        elif not isinstance(raw_betas, list) or len(raw_betas) != 2:
            raise ValueError("adamBetas must contain two numbers in [0, 1)")
        else:
            parsed_betas: list[float] = []
            for value in raw_betas:
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value < 1:
                    raise ValueError("adamBetas must contain two numbers in [0, 1)")
                parsed_betas.append(float(value))
            beta1, beta2 = parsed_betas[0], parsed_betas[1]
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
            beta1=beta1,
            beta2=beta2,
            epsilon=real(fields, "adamEpsilon", 1e-8),
            weight_decay=real(fields, "weightDecay", 0.01),
            momentum=real(fields, "muonMomentum", 0.95),
            nesterov=flag(fields, "muonNesterov", True),
            ns_steps=integer(fields, "muonNsSteps", 5),
            critic_learning_rate_multiplier=real(fields, "criticLearningRateMultiplier", 1.0),
            learning_rate_schedule=schedule,
            warmup_updates=integer(fields, "warmupUpdates", 0, minimum=0),
            decay_updates=decay_updates,
            min_learning_rate_ratio=min_ratio,
        )

    def to_json(self) -> JSONObject:
        result: JSONObject = {
            "learningRate": self.learning_rate,
            "adamBetas": [self.beta1, self.beta2],
            "adamEpsilon": self.epsilon,
            "weightDecay": self.weight_decay,
            "muonMomentum": self.momentum,
            "muonNesterov": self.nesterov,
            "muonNsSteps": self.ns_steps,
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
    wait_milliseconds: int = DEFAULT_ROLLOUT_BATCH_WAIT_MS
    work_limit: int = DEFAULT_ROLLOUT_BATCH_WORK_LIMIT
    max_in_flight: int = 1

    def __post_init__(self) -> None:
        if type(self.concurrency) is not int or self.concurrency < 1:
            raise ValueError("rolloutConcurrency must be an integer of at least 1")
        if type(self.batch_size) is not int or self.batch_size < 1:
            raise ValueError("rolloutBatchSize must be an integer of at least 1")
        if type(self.wait_milliseconds) is not int or self.wait_milliseconds < 0:
            raise ValueError("rolloutBatchWaitMilliseconds must be a nonnegative integer")
        if type(self.work_limit) is not int or self.work_limit < 1:
            raise ValueError("rolloutBatchWorkLimit must be an integer of at least 1")
        if type(self.max_in_flight) is not int or self.max_in_flight < 1:
            raise ValueError("onlineMaximumInFlight must be an integer of at least 1")

    @property
    def target_batch_width(self) -> int:
        return min(self.batch_size, self.max_in_flight)

    @property
    def wait_seconds(self) -> float:
        return self.wait_milliseconds / 1000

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
            wait_milliseconds=integer(fields, "rolloutBatchWaitMilliseconds", DEFAULT_ROLLOUT_BATCH_WAIT_MS, minimum=0),
            work_limit=integer(fields, "rolloutBatchWorkLimit", DEFAULT_ROLLOUT_BATCH_WORK_LIMIT),
            max_in_flight=integer(fields, "onlineMaximumInFlight", concurrency),
        )


@dataclass(frozen=True, slots=True)
class RoleSamplingConfig:
    exploration_fraction: float = _codec_field("real", default=0.25)
    groups_per_window: int = _codec_field("int", default=8, minimum=2)
    ascension_gap_weight: float = _codec_field("real", default=0.20, minimum=0.0, omit_default=True)
    need_temperature: float = _codec_field("real", default=0.35, minimum=0.0, omit_default=True)
    max_role_share: float = _codec_field("real", default=0.35, minimum=0.0, omit_default=True)

    def __post_init__(self) -> None:
        if not 0 < self.exploration_fraction <= 1:
            raise ValueError("curriculum.roleSampling.explorationFraction must be in (0, 1]")
        if self.ascension_gap_weight < 0:
            raise ValueError("curriculum.roleSampling.ascensionGapWeight must be >= 0")
        if self.need_temperature <= 0:
            raise ValueError("curriculum.roleSampling.needTemperature must be positive")
        if not 0 < self.max_role_share <= 1:
            raise ValueError("curriculum.roleSampling.maxRoleShare must be in (0, 1]")

    @classmethod
    def from_json(cls, fields: JSONObject) -> RoleSamplingConfig:
        return _decode_dataclass(cls, fields)

    def to_json(self) -> JSONObject:
        return _encode_dataclass(self)


@dataclass(frozen=True, slots=True)
class CurriculumConfig:
    max_ascension: int = _codec_field("int", json_default=10, minimum=0)
    promotion_win_rate: float = _codec_field("real")
    retention_fraction: float = _codec_field("real", json_default=0.25)
    frontier_min_fraction: float = _codec_field("real", json_default=0.5)
    consecutive_passes: int = _codec_field("int", json_default=2, minimum=1)
    role_sampling: RoleSamplingConfig | None = _codec_field(
        "nested", default=None, optional=True, nested_cls=RoleSamplingConfig,
    )
    promotion_min_eval_win_rate: float | None = _codec_field("real", default=None, optional=True, minimum=0.0)
    frontier_preview_fraction: float = _codec_field("real", default=0.0, minimum=0.0, omit_default=True)
    preview_min_win_rate: float = _codec_field("real", default=0.35, minimum=0.0, omit_default=True)
    preview_min_verified: int = _codec_field("int", default=16, minimum=1, omit_default=True)

    def __post_init__(self) -> None:
        if not 0 < self.promotion_win_rate <= 1:
            raise ValueError("curriculum.promotionWinRate must be in (0, 1]")
        if not 0 < self.retention_fraction < 1:
            raise ValueError("curriculum.retentionFraction must be in (0, 1)")
        if not 0 < self.frontier_min_fraction < 1:
            raise ValueError("curriculum.frontierMinFraction must be in (0, 1)")
        if Fraction(str(self.frontier_min_fraction)) + Fraction(str(self.retention_fraction)) > 1:
            raise ValueError("curriculum.frontierMinFraction and retentionFraction must sum to at most 1")
        if self.promotion_min_eval_win_rate is not None and not 0 <= self.promotion_min_eval_win_rate <= 1:
            raise ValueError("curriculum.promotionMinEvalWinRate must be in [0, 1]")
        if not 0 <= self.frontier_preview_fraction <= 0.5:
            raise ValueError("curriculum.frontierPreviewFraction must be in [0, 0.5]")
        if not 0 <= self.preview_min_win_rate <= 1:
            raise ValueError("curriculum.previewMinWinRate must be in [0, 1]")
        if type(self.preview_min_verified) is not int or self.preview_min_verified < 1:
            raise ValueError("curriculum.previewMinVerified must be an integer of at least 1")

    @classmethod
    def from_json(cls, fields: JSONObject, initial_ascension: int) -> CurriculumConfig:
        cfg = _decode_dataclass(cls, fields)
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
    "rolloutCharacters", "curriculum", "rolloutConcurrency", "rolloutBatchSize", "rolloutBatchWaitMilliseconds",
    "rolloutBatchWorkLimit", "onlineMaximumInFlight", "trainingMemoryBudgetMiB", "behaviorLogProbabilityTolerance",
    "learningRate", "criticLearningRateMultiplier", "adamBetas", "adamEpsilon",
    "muonMomentum", "muonNesterov", "muonNsSteps", "weightDecay", "maxGradNorm", "learningRateSchedule",
    "warmupUpdates", "decayUpdates", "minLearningRateRatio", "advantageNormFloor",
    "combatPolicyWeight", "betweenCombatPolicyWeight",
    "combatEntropyWeight", "betweenCombatEntropyWeight", "adaptiveEntropy",
    "criticValueWeight", "criticLambda", "criticRelativeLossWeight",
    "combatLambda", "betaTargetEv", "floorAnnealThreshold",
    "criticMaxGradNorm", "criticTrunkGradScale",
    "differenceWeight", "differenceMinColdStartRounds", "differenceAnnealRounds", "differenceConflictThreshold",
    "differenceGradCap", "sceneEncoderEmaDecay",
    "ppoClipEps", "ppoEpochs", "targetKl", "efficiencyPenalty",
    "engine", "evaluation",
})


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
        from autospire.training.rloo_math import RLOOOptions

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

    def optimizer_configuration(self) -> JSONObject:
        return self.optimizer.to_json()
