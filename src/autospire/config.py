"""Validation and declarative stdlib dataclass codec for model and training configurations."""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from dataclasses import MISSING, dataclass, field
from dataclasses import fields as dataclass_fields
from fractions import Fraction
from math import isfinite
from pathlib import Path
from re import Match, fullmatch, sub
from typing import Any, Literal, TypeGuard, cast

from autospire.json_types import JSONObject, JSONValue, json_object, load_json

type Precision = Literal["float32", "bfloat16"]
type LearningRateSchedule = Literal["constant", "linear", "cosine", "cosine_restarts", "adaptive_kl"]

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
_PLAYABLE_CHARACTERS = frozenset(DEFAULT_CHARACTER_EXPERT_CHARACTERS)
_KNOWN_SCENES = frozenset(("combat", "card_select", "map", "meta"))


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
    """Dense ReLU² FFN hidden width (standard 4x expansion)."""
    return 4 * width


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
    return max(1024, (total_mib * 80 // 100) - 1024)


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
    event_omit: Literal["never", "none", "default"] = "never"
    nested_cls: type[Any] | None = None
    decoder: Callable[[JSONObject, str], Any] | None = None
    encoder: Callable[[Any], JSONValue] | None = None


def _codec_field(
    kind: Literal["int", "real", "str", "bool", "nested", "custom"],
    *,
    default: Any = MISSING,
    default_factory: Any = MISSING,
    key: str | None = None,
    minimum: float | None = None,
    optional: bool = False,
    omit_default: bool = False,
    event_omit: Literal["never", "none", "default"] = "never",
    nested_cls: type[Any] | None = None,
    decoder: Callable[[JSONObject, str], Any] | None = None,
    encoder: Callable[[Any], JSONValue] | None = None,
) -> Any:
    spec = _CodecSpec(
        kind=kind, key=key, minimum=minimum, optional=optional, omit_default=omit_default,
        event_omit=event_omit, nested_cls=nested_cls, decoder=decoder, encoder=encoder,
    )
    if default_factory is not MISSING:
        return field(default_factory=default_factory, metadata={"codec": spec})
    if default is MISSING:
        return field(metadata={"codec": spec})
    return field(default=default, metadata={"codec": spec})


def _codec_keys(cls: type[Any]) -> frozenset[str]:
    return frozenset(
        spec.key or _to_camel(f.name)
        for f in dataclass_fields(cast(Any, cls))
        if (spec := f.metadata.get("codec")) is not None
    )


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


def _encode_event_fields(instance: Any) -> JSONObject:
    result: JSONObject = {}
    for f in dataclass_fields(instance):
        spec: _CodecSpec | None = f.metadata.get("codec")
        if spec is None:
            continue
        value = getattr(instance, f.name)
        if spec.event_omit == "none" and value is None:
            continue
        if spec.event_omit == "default" and f.default is not MISSING and value == f.default:
            continue
        if spec.encoder is not None:
            result[f.name] = spec.encoder(value)
        elif spec.kind == "nested":
            result[f.name] = value.to_json() if value is not None else None
        else:
            result[f.name] = value
    return result


# ============================================================================
# Configuration Dataclasses
# ============================================================================

@dataclass(frozen=True, slots=True)
class CriticConfig:
    layers: int = _codec_field("int", default=DEFAULT_CRITIC_LAYERS, minimum=1)
    readout_layers: int = _codec_field("int", default=1, minimum=0, omit_default=True)
    hl_gauss_bins: int = _codec_field("int", default=128, minimum=2, omit_default=True)
    value_min: float = _codec_field("real", default=-0.5, minimum=-1000.0, omit_default=True)
    value_max: float = _codec_field("real", default=7.5, minimum=-1000.0, omit_default=True)
    hl_gauss_sigma_ratio: float = _codec_field("real", default=0.75, omit_default=True)
    stop_gradient: bool = _codec_field("bool", default=False, omit_default=True)
    trunk_grad_scale: float = _codec_field("real", default=0.2, omit_default=True)
    value_loss_weight: float = _codec_field("real", default=0.5, omit_default=True)
    macro_value_loss_weight: float = _codec_field("real", default=0.5, omit_default=True)
    win_aux_weight: float = _codec_field("real", default=0.25, omit_default=True)
    hp_aux_weight: float = _codec_field("real", default=0.10, omit_default=True)

    def __post_init__(self) -> None:
        if type(self.layers) is not int or self.layers < 1:
            raise ValueError("critic.layers must be an integer of at least 1")
        if type(self.readout_layers) is not int or self.readout_layers < 0:
            raise ValueError("critic.readoutLayers must be an integer of at least 0")
        if type(self.hl_gauss_bins) is not int or self.hl_gauss_bins < 2:
            raise ValueError("critic.hlGaussBins must be an integer of at least 2")
        if (
            isinstance(self.value_min, bool)
            or isinstance(self.value_max, bool)
            or not isfinite(self.value_min)
            or not isfinite(self.value_max)
            or self.value_min >= self.value_max
        ):
            raise ValueError("critic.valueMin must be strictly less than critic.valueMax")
        if isinstance(self.hl_gauss_sigma_ratio, bool) or not isfinite(self.hl_gauss_sigma_ratio) or self.hl_gauss_sigma_ratio <= 0:
            raise ValueError("critic.hlGaussSigmaRatio must be positive and finite")
        if not isinstance(self.stop_gradient, bool):
            raise ValueError("critic.stopGradient must be a boolean")
        if isinstance(self.trunk_grad_scale, bool) or not isfinite(self.trunk_grad_scale) or not 0.0 <= self.trunk_grad_scale <= 1.0:
            raise ValueError("critic.trunkGradScale must be in [0, 1]")
        for key, value in (
            ("critic.valueLossWeight", self.value_loss_weight),
            ("critic.macroValueLossWeight", self.macro_value_loss_weight),
            ("critic.winAuxWeight", self.win_aux_weight),
            ("critic.hpAuxWeight", self.hp_aux_weight),
        ):
            if isinstance(value, bool) or not isfinite(value) or value < 0:
                raise ValueError(f"{key} must be finite and nonnegative")

    @property
    def effective_trunk_grad_scale(self) -> float:
        return 0.0 if self.stop_gradient else float(self.trunk_grad_scale)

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


def _decode_scene_logit_softcaps(raw: JSONObject, key: str) -> dict[str, float] | None:
    value = raw.get(key)
    if value is None:
        return None
    if not isinstance(value, dict) or not value:
        raise ValueError("sceneLogitSoftcaps must be a nonempty mapping of scene name to positive float")
    parsed: dict[str, float] = {}
    for scene, cap in value.items():
        if not isinstance(scene, str) or scene not in _KNOWN_SCENES:
            raise ValueError(f"sceneLogitSoftcaps contains unknown scene: {scene!r}")
        if isinstance(cap, bool) or not isinstance(cap, (int, float)) or not isfinite(cap) or cap <= 0:
            raise ValueError(f"sceneLogitSoftcaps.{scene} must be positive and finite")
        parsed[scene] = float(cap)
    return parsed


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
    noncombat_map_depth: int = _codec_field("int", default=DEFAULT_NONCOMBAT_MAP_DEPTH, minimum=0)
    logit_softcap: float | None = _codec_field("real", default=None, optional=True)
    scene_logit_softcaps: dict[str, float] | None = _codec_field(
        "custom", default=None, optional=True,
        decoder=_decode_scene_logit_softcaps,
        encoder=lambda caps: dict(caps) if caps is not None else None,
    )
    group_logit_softcap: float | None = _codec_field("real", default=None, optional=True)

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
        if type(self.noncombat_map_depth) is not int or self.noncombat_map_depth < 0 or self.noncombat_map_depth > 2**31 - 1:
            raise ValueError("noncombatMapDepth must be a nonnegative int32")
        if self.logit_softcap is not None and (
            isinstance(self.logit_softcap, bool) or not isfinite(self.logit_softcap) or self.logit_softcap <= 0
        ):
            raise ValueError("logitSoftcap must be a positive finite number")
        if self.scene_logit_softcaps is not None:
            for scene, cap in self.scene_logit_softcaps.items():
                if scene not in _KNOWN_SCENES or isinstance(cap, bool) or not isfinite(cap) or cap <= 0:
                    raise ValueError(f"Invalid sceneLogitSoftcaps entry: {scene!r}={cap!r}")
        if self.group_logit_softcap is not None and (
            isinstance(self.group_logit_softcap, bool)
            or not isfinite(self.group_logit_softcap)
            or self.group_logit_softcap <= 0
        ):
            raise ValueError("groupLogitSoftcap must be a positive finite number")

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
    learning_rate: float = _codec_field("real")
    weight_decay: float = _codec_field("real", default=0.01)
    critic_learning_rate_multiplier: float = _codec_field("real", default=1.0, omit_default=True)
    critic_learning_rate: float | None = _codec_field("real", default=None, optional=True, event_omit="none")
    learning_rate_schedule: LearningRateSchedule = _codec_field(
        "str", default="constant", omit_default=True, event_omit="default",
    )
    warmup_updates: int = _codec_field("int", default=0, minimum=0, omit_default=True, event_omit="default")
    decay_updates: int | None = _codec_field("int", default=None, optional=True, event_omit="none")
    min_learning_rate_ratio: float | None = _codec_field("real", default=None, optional=True, event_omit="none")
    adaptive_kl_target: float | None = _codec_field("real", default=None, optional=True, event_omit="none")
    adaptive_kl_min_learning_rate: float | None = _codec_field("real", default=None, optional=True, event_omit="none")
    adaptive_kl_max_learning_rate: float | None = _codec_field("real", default=None, optional=True, event_omit="none")
    adaptive_kl_factor: float | None = _codec_field("real", default=None, optional=True, event_omit="none")
    adaptive_kl_ema_decay: float | None = _codec_field("real", default=None, optional=True, event_omit="none")
    adaptive_kl_increase_factor: float | None = _codec_field("real", default=None, optional=True, event_omit="none")
    adaptive_kl_cooldown_rounds: int | None = _codec_field(
        "int", default=None, optional=True, minimum=0, event_omit="none",
    )
    adaptive_kl_increase_patience: int | None = _codec_field(
        "int", default=None, optional=True, minimum=1, event_omit="none",
    )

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
        if self.critic_learning_rate is not None and (
            isinstance(self.critic_learning_rate, bool)
            or not isfinite(self.critic_learning_rate)
            or not 0 < self.critic_learning_rate <= _FLOAT32_MAX
        ):
            raise ValueError("criticLearningRate must be positive and finite")
        if self.learning_rate_schedule not in ("constant", "linear", "cosine", "cosine_restarts", "adaptive_kl"):
            raise ValueError("learningRateSchedule must be constant, linear, cosine, cosine_restarts or adaptive_kl")
        if type(self.warmup_updates) is not int or self.warmup_updates < 0:
            raise ValueError("warmupUpdates must be a nonnegative integer")
        adaptive_fields = (
            self.adaptive_kl_target,
            self.adaptive_kl_min_learning_rate,
            self.adaptive_kl_max_learning_rate,
            self.adaptive_kl_factor,
            self.adaptive_kl_ema_decay,
            self.adaptive_kl_increase_factor,
            self.adaptive_kl_cooldown_rounds,
            self.adaptive_kl_increase_patience,
        )
        if self.learning_rate_schedule == "adaptive_kl":
            if self.decay_updates is not None or self.min_learning_rate_ratio is not None:
                raise ValueError("decayUpdates and minLearningRateRatio are not used with adaptive_kl")
            target = 0.0035 if self.adaptive_kl_target is None else self.adaptive_kl_target
            if isinstance(target, bool) or not isfinite(target) or target <= 0:
                raise ValueError("adaptiveKlTarget must be positive")
            min_lr = (
                self.learning_rate * 0.25
                if self.adaptive_kl_min_learning_rate is None
                else self.adaptive_kl_min_learning_rate
            )
            if isinstance(min_lr, bool) or not isfinite(min_lr) or not 0 < min_lr <= self.learning_rate:
                raise ValueError("adaptiveKlMinLearningRate must be in (0, learningRate]")
            max_lr = (
                min(_FLOAT32_MAX / max(1.0, self.critic_learning_rate_multiplier), self.learning_rate * 2.0)
                if self.adaptive_kl_max_learning_rate is None
                else self.adaptive_kl_max_learning_rate
            )
            if (
                isinstance(max_lr, bool)
                or not isfinite(max_lr)
                or not self.learning_rate <= max_lr <= _FLOAT32_MAX
                or max_lr * self.critic_learning_rate_multiplier > _FLOAT32_MAX
            ):
                raise ValueError("adaptiveKlMaxLearningRate must be >= learningRate and finite")
            factor = 1.08 if self.adaptive_kl_factor is None else self.adaptive_kl_factor
            if isinstance(factor, bool) or not isfinite(factor) or not 1.0 < factor <= 2.0:
                raise ValueError("adaptiveKlFactor must be in (1, 2]")
            ema_decay = 0.85 if self.adaptive_kl_ema_decay is None else self.adaptive_kl_ema_decay
            if isinstance(ema_decay, bool) or not isfinite(ema_decay) or not 0.0 <= ema_decay < 1.0:
                raise ValueError("adaptiveKlEmaDecay must be in [0, 1)")
            inc_factor = (
                min(factor, 1.03)
                if self.adaptive_kl_increase_factor is None
                else self.adaptive_kl_increase_factor
            )
            if isinstance(inc_factor, bool) or not isfinite(inc_factor) or not 1.0 < inc_factor <= 2.0:
                raise ValueError("adaptiveKlIncreaseFactor must be in (1, 2]")
            cooldown = 8 if self.adaptive_kl_cooldown_rounds is None else self.adaptive_kl_cooldown_rounds
            if type(cooldown) is not int or cooldown < 0:
                raise ValueError("adaptiveKlCooldownRounds must be a nonnegative integer")
            patience = 4 if self.adaptive_kl_increase_patience is None else self.adaptive_kl_increase_patience
            if type(patience) is not int or patience < 1:
                raise ValueError("adaptiveKlIncreasePatience must be a positive integer")
            object.__setattr__(self, "adaptive_kl_target", float(target))
            object.__setattr__(self, "adaptive_kl_min_learning_rate", float(min_lr))
            object.__setattr__(self, "adaptive_kl_max_learning_rate", float(max_lr))
            object.__setattr__(self, "adaptive_kl_factor", float(factor))
            object.__setattr__(self, "adaptive_kl_ema_decay", float(ema_decay))
            object.__setattr__(self, "adaptive_kl_increase_factor", float(inc_factor))
            object.__setattr__(self, "adaptive_kl_cooldown_rounds", int(cooldown))
            object.__setattr__(self, "adaptive_kl_increase_patience", int(patience))
        else:
            if any(v is not None for v in adaptive_fields):
                raise ValueError("adaptiveKl* settings require an adaptive_kl learningRateSchedule")
            if self.learning_rate_schedule == "constant":
                if self.decay_updates is not None or self.min_learning_rate_ratio is not None:
                    raise ValueError(
                        "decayUpdates and minLearningRateRatio require a linear, cosine or cosine_restarts learningRateSchedule"
                    )
            else:
                if type(self.decay_updates) is not int or self.decay_updates < 1:
                    raise ValueError("decayUpdates must be an integer of at least 1")
                floor = 0.0 if self.min_learning_rate_ratio is None else self.min_learning_rate_ratio
                if isinstance(floor, bool) or not isfinite(floor) or not 0 <= floor <= 1:
                    raise ValueError("minLearningRateRatio must be in [0, 1]")
                object.__setattr__(self, "min_learning_rate_ratio", float(floor))

    @classmethod
    def from_json(cls, fields: JSONObject) -> OptimizerConfig:
        return _decode_dataclass(cls, fields)

    def to_json(self) -> JSONObject:
        result = _encode_dataclass(self)
        if self.warmup_updates or self.learning_rate_schedule != "constant":
            result["learningRateSchedule"] = self.learning_rate_schedule
            result["warmupUpdates"] = self.warmup_updates
        return result

    def to_event_fields(self) -> JSONObject:
        result = _encode_event_fields(self)
        if self.warmup_updates or self.learning_rate_schedule != "constant":
            result["learning_rate_schedule"] = self.learning_rate_schedule
            result["warmup_updates"] = self.warmup_updates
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
class RewardConfig:
    """Victory-dominant task rewards with optional conservative potential-based shaping (PBRS)."""

    floor_reward: float = _codec_field("real", default=0.02)
    act1_boss_reward: float = _codec_field("real", default=0.10)
    act2_boss_reward: float = _codec_field("real", default=0.50)
    act3_first_boss_reward: float = _codec_field("real", default=1.50)
    victory_reward: float = _codec_field("real", default=4.00)
    progress_scale: float = _codec_field("real", default=0.0)
    macro_progress_scale: float | None = _codec_field("real", default=None, optional=True, omit_default=True)
    pbrs_scale: float = _codec_field("real", default=0.0, omit_default=True)
    withhold_progress_until_win: bool = _codec_field("bool", default=False)

    def __post_init__(self) -> None:
        for key, value in (
            ("rewards.floorReward", self.floor_reward),
            ("rewards.act1BossReward", self.act1_boss_reward),
            ("rewards.act2BossReward", self.act2_boss_reward),
            ("rewards.act3FirstBossReward", self.act3_first_boss_reward),
            ("rewards.victoryReward", self.victory_reward),
            ("rewards.progressScale", self.progress_scale),
            ("rewards.pbrsScale", self.pbrs_scale),
        ):
            if isinstance(value, bool) or not isfinite(value) or value < 0:
                raise ValueError(f"{key} must be finite and nonnegative")
        if self.macro_progress_scale is not None and (
            isinstance(self.macro_progress_scale, bool)
            or not isfinite(self.macro_progress_scale)
            or self.macro_progress_scale < 0
        ):
            raise ValueError("rewards.macroProgressScale must be finite and nonnegative")
        if not isinstance(self.withhold_progress_until_win, bool):
            raise ValueError("rewards.withholdProgressUntilWin must be a boolean")

    @property
    def effective_macro_progress_scale(self) -> float:
        return self.progress_scale if self.macro_progress_scale is None else self.macro_progress_scale

    @classmethod
    def from_json(cls, fields: JSONObject) -> RewardConfig:
        return _decode_dataclass(cls, fields, reject_unknown=True, label="rewards")

    def to_json(self) -> JSONObject:
        return _encode_dataclass(self)


@dataclass(frozen=True, slots=True)
class CurriculumConfig:
    max_ascension: int = _codec_field("int", default=10, minimum=0)
    initial_ascension: int = _codec_field("int", default=0, minimum=0)
    frontier_fraction: float = _codec_field("real", default=0.55)
    previous_fraction: float = _codec_field("real", default=0.20)
    preview_fraction: float = _codec_field("real", default=0.15)
    retention_fraction: float = _codec_field("real", default=0.10)
    promotion_win_rate: float = _codec_field("real", default=0.55)
    force_promotion_win_rate: float = _codec_field("real", default=0.85)
    consecutive_passes: int = _codec_field("int", default=2)
    cooldown_rounds: int = _codec_field("int", default=32, minimum=0, omit_default=True)
    backoff_win_rate: float = _codec_field("real", default=0.10, omit_default=True)
    backoff_recovery_win_rate: float = _codec_field("real", default=0.18, omit_default=True)
    backoff_eval_drop: float = _codec_field("real", default=0.25, omit_default=True)
    backoff_min_verified: int = _codec_field("int", default=64, minimum=1, omit_default=True)

    def __post_init__(self) -> None:
        if type(self.max_ascension) is not int or not 0 <= self.max_ascension <= 10:
            raise ValueError("curriculum.maxAscension must be an integer in 0..10")
        if type(self.initial_ascension) is not int or not 0 <= self.initial_ascension <= self.max_ascension:
            raise ValueError("curriculum.initialAscension must be an integer in 0..maxAscension")
        if type(self.consecutive_passes) is not int or self.consecutive_passes < 1:
            raise ValueError("curriculum.consecutivePasses must be a positive integer")
        if type(self.cooldown_rounds) is not int or self.cooldown_rounds < 0:
            raise ValueError("curriculum.cooldownRounds must be a nonnegative integer")
        if type(self.backoff_min_verified) is not int or self.backoff_min_verified < 1:
            raise ValueError("curriculum.backoffMinVerified must be a positive integer")
        if isinstance(self.promotion_win_rate, bool) or not 0 < self.promotion_win_rate <= 1:
            raise ValueError("curriculum.promotionWinRate must be in (0, 1]")
        if (
            isinstance(self.force_promotion_win_rate, bool)
            or not self.promotion_win_rate <= self.force_promotion_win_rate <= 1
        ):
            raise ValueError("curriculum.forcePromotionWinRate must be in [promotionWinRate, 1]")
        if isinstance(self.backoff_win_rate, bool) or not 0 <= self.backoff_win_rate <= 1:
            raise ValueError("curriculum.backoffWinRate must be in [0, 1]")
        if (
            isinstance(self.backoff_recovery_win_rate, bool)
            or not self.backoff_win_rate <= self.backoff_recovery_win_rate <= 1
        ):
            raise ValueError("curriculum.backoffRecoveryWinRate must be in [backoffWinRate, 1]")
        if isinstance(self.backoff_eval_drop, bool) or not 0 < self.backoff_eval_drop <= 1:
            raise ValueError("curriculum.backoffEvalDrop must be in (0, 1]")
        for key, value in (
            ("curriculum.frontierFraction", self.frontier_fraction),
            ("curriculum.previousFraction", self.previous_fraction),
            ("curriculum.previewFraction", self.preview_fraction),
            ("curriculum.retentionFraction", self.retention_fraction),
        ):
            if isinstance(value, bool) or not 0 <= value <= 1:
                raise ValueError(f"{key} must be in [0, 1]")
        if self.frontier_fraction <= 0:
            raise ValueError("curriculum.frontierFraction must be positive")
        total = (
            Fraction(str(self.frontier_fraction))
            + Fraction(str(self.previous_fraction))
            + Fraction(str(self.preview_fraction))
            + Fraction(str(self.retention_fraction))
        )
        if total != 1:
            raise ValueError(
                "curriculum frontierFraction + previousFraction + previewFraction + retentionFraction must sum to 1"
            )

    @classmethod
    def from_json(cls, fields: JSONObject) -> CurriculumConfig:
        if "forcePromotionWinRate" not in fields:
            promo = fields.get("promotionWinRate")
            if isinstance(promo, (int, float)) and not isinstance(promo, bool) and promo > 0.85:
                fields = {**fields, "forcePromotionWinRate": float(promo)}
        return _decode_dataclass(cls, fields, reject_unknown=True, label="curriculum")

    def to_json(self) -> JSONObject:
        return _encode_dataclass(self)


_DEFAULT_FORK_SCENE_WEIGHTS: tuple[tuple[str, float], ...] = (
    ("card_select", 0.12),
    ("map", 0.06),
)


def _default_fork_scene_weights() -> dict[str, float]:
    return dict(_DEFAULT_FORK_SCENE_WEIGHTS)


def _decode_fork_scene_weights(raw: JSONObject, key: str) -> dict[str, float]:
    value = raw.get(key)
    if value is None:
        return _default_fork_scene_weights()
    if not isinstance(value, dict):
        raise ValueError("forking.sceneWeights must be a mapping of scene name to probability in [0, 1]")
    parsed: dict[str, float] = {}
    for scene, weight in value.items():
        if not isinstance(scene, str) or scene not in _KNOWN_SCENES:
            raise ValueError(f"forking.sceneWeights contains unknown scene: {scene!r}")
        if (
            isinstance(weight, bool)
            or not isinstance(weight, (int, float))
            or not isfinite(weight)
            or not 0.0 <= weight <= 1.0
        ):
            raise ValueError(f"forking.sceneWeights.{scene} must be finite and in [0, 1]")
        parsed[scene] = float(weight)
    return parsed


@dataclass(frozen=True, slots=True)
class ForkingConfig:
    """Configuration for general K-way Y-Tree counterfactual RB-RLOO forking."""

    enabled: bool = _codec_field("bool", default=False)
    max_branches: int = _codec_field("int", default=2, minimum=2)
    min_action_prob: float = _codec_field("real", default=0.05, minimum=0.0)
    max_top1_prob: float = _codec_field("real", default=0.85, minimum=0.0)
    min_entropy: float = _codec_field("real", default=0.20, minimum=0.0)
    min_floor: int = _codec_field("int", default=1, minimum=0)
    max_act: int = _codec_field("int", default=2, minimum=1)
    min_win_rate: float = _codec_field("real", default=0.0, minimum=0.0)
    max_win_rate: float = _codec_field("real", default=1.0, minimum=0.0)
    scene_weights: dict[str, float] = _codec_field(
        "custom",
        default_factory=_default_fork_scene_weights,
        decoder=_decode_fork_scene_weights,
        encoder=lambda weights: dict(weights),
    )
    max_fork_budget_fraction: float = _codec_field("real", default=0.25, minimum=0.0)
    max_family_lag_rounds: int = _codec_field("int", default=4, minimum=1)
    fork_loss_weight: float = _codec_field("real", default=1.0, omit_default=True)
    max_forks_per_root: int = _codec_field("int", default=1, minimum=1, omit_default=True)
    require_full_branches: bool = _codec_field("bool", default=False, omit_default=True)

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError("forking.enabled must be a boolean")
        if type(self.max_branches) is not int or not 2 <= self.max_branches <= 4:
            raise ValueError("forking.maxBranches must be an integer in 2..4")
        if (
            isinstance(self.min_action_prob, bool)
            or not isinstance(self.min_action_prob, (int, float))
            or not isfinite(self.min_action_prob)
            or not 0.0 <= self.min_action_prob <= 0.5
        ):
            raise ValueError("forking.minActionProb must be finite and in [0, 0.5]")
        if (
            isinstance(self.max_top1_prob, bool)
            or not isinstance(self.max_top1_prob, (int, float))
            or not isfinite(self.max_top1_prob)
            or not 0.0 < self.max_top1_prob < 1.0
        ):
            raise ValueError("forking.maxTop1Prob must be finite and in (0, 1)")
        if (
            isinstance(self.min_entropy, bool)
            or not isinstance(self.min_entropy, (int, float))
            or not isfinite(self.min_entropy)
            or self.min_entropy < 0.0
        ):
            raise ValueError("forking.minEntropy must be finite and nonnegative")
        if type(self.min_floor) is not int or self.min_floor < 0:
            raise ValueError("forking.minFloor must be a nonnegative integer")
        if type(self.max_act) is not int or not 1 <= self.max_act <= 3:
            raise ValueError("forking.maxAct must be an integer in 1..3")
        if (
            isinstance(self.min_win_rate, bool)
            or not isinstance(self.min_win_rate, (int, float))
            or not isfinite(self.min_win_rate)
            or not 0.0 <= self.min_win_rate <= 1.0
        ):
            raise ValueError("forking.minWinRate must be finite and in [0, 1]")
        if (
            isinstance(self.max_win_rate, bool)
            or not isinstance(self.max_win_rate, (int, float))
            or not isfinite(self.max_win_rate)
            or not self.min_win_rate <= self.max_win_rate <= 1.0
        ):
            raise ValueError("forking.maxWinRate must be finite and in [minWinRate, 1]")
        if not isinstance(self.scene_weights, dict):
            raise ValueError("forking.sceneWeights must be a mapping of scene name to probability in [0, 1]")
        validated_weights: dict[str, float] = {}
        for scene, weight in self.scene_weights.items():
            if not isinstance(scene, str) or scene not in _KNOWN_SCENES:
                raise ValueError(f"forking.sceneWeights contains unknown scene: {scene!r}")
            if (
                isinstance(weight, bool)
                or not isinstance(weight, (int, float))
                or not isfinite(weight)
                or not 0.0 <= weight <= 1.0
            ):
                raise ValueError(f"forking.sceneWeights.{scene} must be finite and in [0, 1]")
            validated_weights[scene] = float(weight)
        if (
            isinstance(self.max_fork_budget_fraction, bool)
            or not isinstance(self.max_fork_budget_fraction, (int, float))
            or not isfinite(self.max_fork_budget_fraction)
            or not 0.0 < self.max_fork_budget_fraction <= 4.0
        ):
            raise ValueError("forking.maxForkBudgetFraction must be finite and in (0, 4]")
        if type(self.max_family_lag_rounds) is not int or self.max_family_lag_rounds < 1:
            raise ValueError("forking.maxFamilyLagRounds must be a positive integer")
        if (
            isinstance(self.fork_loss_weight, bool)
            or not isinstance(self.fork_loss_weight, (int, float))
            or not isfinite(self.fork_loss_weight)
            or not 0.0 < self.fork_loss_weight <= 64.0
        ):
            raise ValueError("forking.forkLossWeight must be finite and in (0, 64]")
        if type(self.max_forks_per_root) is not int or not 1 <= self.max_forks_per_root <= 16:
            raise ValueError("forking.maxForksPerRoot must be an integer in 1..16")
        if not isinstance(self.require_full_branches, bool):
            raise ValueError("forking.requireFullBranches must be a boolean")
        object.__setattr__(self, "min_action_prob", float(self.min_action_prob))
        object.__setattr__(self, "max_top1_prob", float(self.max_top1_prob))
        object.__setattr__(self, "min_entropy", float(self.min_entropy))
        object.__setattr__(self, "min_win_rate", float(self.min_win_rate))
        object.__setattr__(self, "max_win_rate", float(self.max_win_rate))
        object.__setattr__(self, "scene_weights", validated_weights)
        object.__setattr__(self, "max_fork_budget_fraction", float(self.max_fork_budget_fraction))
        object.__setattr__(self, "fork_loss_weight", float(self.fork_loss_weight))

    @classmethod
    def from_json(cls, fields: JSONObject) -> ForkingConfig:
        return _decode_dataclass(cls, fields, reject_unknown=True, label="forking")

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


_TRAINING_OWN_FIELDS = frozenset({
    "rounds", "groupsPerRound", "groupSize", "trainingSeed",
    "checkpointEveryRounds", "checkpointArchiveEveryRounds",
    "rolloutCharacters", "rolloutAscensions", "curriculum", "rewards", "forking",
    "restartFraction", "restartBankSize",
    "rolloutConcurrency", "rolloutBatchSize", "rolloutBatchWorkLimit",
    "asyncPipelineLag", "trainingMemoryBudgetMiB",
    "engine", "evaluation",
})


class RLOOError(ValueError):
    """A trajectory, option, or model result fails the synchronous update contract."""


@dataclass(frozen=True, slots=True)
class RLOOOptions:
    gamma: float = _codec_field("real", default=1.0)
    gae_lambda: float = _codec_field("real", default=0.99)
    macro_gae_lambda: float = _codec_field("real", default=0.97)
    monte_carlo_mix: float = _codec_field("real", default=0.0)
    strategic_monte_carlo_mix: float = _codec_field("real", default=0.15)
    advantage_std_floor: float = _codec_field("real", default=0.1)
    max_grad_norm: float | None = _codec_field("real", default=DEFAULT_MAX_GRAD_NORM, optional=True)
    critic_max_grad_norm: float = _codec_field("real", default=DEFAULT_CRITIC_MAX_GRAD_NORM)
    critic_warmup_rounds: int = _codec_field("int", default=0, minimum=0, event_omit="default")
    policy_update_enabled: bool = True
    ppo_epochs: int = _codec_field("int", default=1)
    update_minibatches: int = _codec_field("int", default=2)
    target_kl: float | None = _codec_field("real", default=0.015, optional=True, event_omit="none")
    combat_entropy_weight: float = _codec_field("real", default=0.005)
    between_combat_entropy_weight: float = _codec_field("real", default=0.003)
    tail_barrier_weight: float = _codec_field("real", default=0.005)
    tail_uniform_mass: float = _codec_field("real", default=0.02)
    proximal_weight_clip: float = _codec_field("real", default=2.0)
    ema_decay: float = _codec_field("real", default=0.999)
    behavior_log_probability_tolerance: float = DEFAULT_BEHAVIOR_LOG_PROBABILITY_TOLERANCE
    ppo_clip_eps: float = _codec_field("real", default=DEFAULT_PPO_CLIP_EPS)
    fork_loss_weight: float = 1.0

    def __post_init__(self) -> None:
        for key, value in (
            ("behaviorLogProbabilityTolerance", self.behavior_log_probability_tolerance),
            ("combatEntropyWeight", self.combat_entropy_weight),
            ("betweenCombatEntropyWeight", self.between_combat_entropy_weight),
            ("tailBarrierWeight", self.tail_barrier_weight),
        ):
            if isinstance(value, bool) or not 0 <= value <= _FLOAT32_MAX:
                raise RLOOError(f"{key} must be finite and nonnegative")
        for key, value in (
            ("gamma", self.gamma),
            ("gaeLambda", self.gae_lambda),
            ("macroGaeLambda", self.macro_gae_lambda),
            ("monteCarloMix", self.monte_carlo_mix),
            ("strategicMonteCarloMix", self.strategic_monte_carlo_mix),
            ("emaDecay", self.ema_decay),
        ):
            if isinstance(value, bool) or not 0 <= value <= 1:
                raise RLOOError(f"{key} must be in [0, 1]")
        if isinstance(self.tail_uniform_mass, bool) or not isfinite(self.tail_uniform_mass) or not 0.0 < self.tail_uniform_mass <= 1.0:
            raise RLOOError("tailUniformMass must be in (0, 1]")
        if isinstance(self.proximal_weight_clip, bool) or not isfinite(self.proximal_weight_clip) or self.proximal_weight_clip < 1.0:
            raise RLOOError("proximalWeightClip must be >= 1.0 and finite")
        if isinstance(self.advantage_std_floor, bool) or not isfinite(self.advantage_std_floor) or self.advantage_std_floor <= 0:
            raise RLOOError("advantageStdFloor must be positive and finite")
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
        if (
            isinstance(self.fork_loss_weight, bool)
            or not isfinite(self.fork_loss_weight)
            or self.fork_loss_weight <= 0.0
        ):
            raise RLOOError("forkLossWeight must be positive and finite")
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

    def to_event_fields(self) -> JSONObject:
        return _encode_event_fields(self)


_TRAINING_CONFIG_FIELDS = (
    _TRAINING_OWN_FIELDS
    | _codec_keys(OptimizerConfig)
    | _codec_keys(RLOOOptions)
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
    rollout_ascensions: dict[str, int]
    rloo_options: RLOOOptions
    rewards: RewardConfig = RewardConfig()
    curriculum: CurriculumConfig | None = None
    forking: ForkingConfig | None = None
    checkpoint_every_rounds: int | None = None
    checkpoint_archive_every_rounds: int = 1024
    async_pipeline_lag: int = 1
    restart_fraction: float = 0.0
    restart_bank_size: int = 96

    def __post_init__(self) -> None:
        if type(self.rounds) is not int or self.rounds < 1:
            raise ValueError("rounds must be an integer of at least 1")
        if type(self.groups_per_round) is not int or self.groups_per_round < 1:
            raise ValueError("groupsPerRound must be an integer of at least 1")
        if type(self.group_size) is not int or self.group_size < 1:
            raise ValueError("groupSize must be an integer of at least 1")
        if type(self.training_seed) is not int or not 0 <= self.training_seed < 2**64:
            raise ValueError("trainingSeed exceeds the unsigned 64-bit range")
        if type(self.async_pipeline_lag) is not int or self.async_pipeline_lag < 0:
            raise ValueError("asyncPipelineLag must be a non-negative integer")
        if self.async_pipeline_lag >= 2 and self.group_size != 1:
            raise ValueError("Streaming rollout (asyncPipelineLag >= 2) requires groupSize == 1")
        if (
            isinstance(self.restart_fraction, bool)
            or not isfinite(self.restart_fraction)
            or not 0.0 <= self.restart_fraction <= 0.75
        ):
            raise ValueError("restartFraction must be finite and in [0, 0.75]")
        if type(self.restart_bank_size) is not int or self.restart_bank_size < 1:
            raise ValueError("restartBankSize must be a positive integer")
        if not self.rloo_options.behavior_log_probability_tolerance:
            raise ValueError("behaviorLogProbabilityTolerance must be positive")
        if self.curriculum is not None and (self.evaluation is None or not self.evaluation.greedy):
            raise ValueError("curriculum requires a configured greedy evaluation")
        if (
            self.forking is not None
            and self.forking.enabled
            and self.rloo_options.fork_loss_weight != self.forking.fork_loss_weight
        ):
            if self.rloo_options.fork_loss_weight == 1.0:
                from dataclasses import replace as _replace_dc

                object.__setattr__(
                    self,
                    "rloo_options",
                    _replace_dc(self.rloo_options, fork_loss_weight=self.forking.fork_loss_weight),
                )
            else:
                raise ValueError(
                    f"Conflicting fork_loss_weight between rloo_options ({self.rloo_options.fork_loss_weight}) "
                    f"and forking ({self.forking.fork_loss_weight})"
                )

    @classmethod
    def from_json(cls, fields: JSONObject) -> TrainingConfig:
        unknown = sorted(set(fields) - _TRAINING_CONFIG_FIELDS)
        if unknown:
            raise ValueError(f"Unknown training fields: {', '.join(unknown)}")
        engine = EngineConfig.from_json(json_object(fields.get("engine"), "engine"))
        rounds = integer(fields, "rounds")
        groups_per_round = integer(fields, "groupsPerRound")
        group_size = integer(fields, "groupSize", minimum=1)
        training_seed = integer(fields, "trainingSeed", minimum=0)
        checkpoint_every_rounds = _optional_integer(fields, "checkpointEveryRounds", minimum=0)
        checkpoint_archive_every_rounds = integer(fields, "checkpointArchiveEveryRounds", 1024, minimum=0)
        async_pipeline_lag = integer(fields, "asyncPipelineLag", 1, minimum=0)
        raw_rf = fields.get("restartFraction", 0.0)
        if isinstance(raw_rf, bool) or not isinstance(raw_rf, (int, float)):
            raise ValueError("restartFraction must be a number in [0, 0.75]")
        restart_fraction = float(raw_rf)
        restart_bank_size = integer(fields, "restartBankSize", 96, minimum=1)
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
        raw_rewards = fields.get("rewards")
        rewards = (
            RewardConfig.from_json(json_object(raw_rewards, "rewards"))
            if raw_rewards is not None
            else RewardConfig()
        )
        raw_forking = fields.get("forking")
        forking = (
            ForkingConfig.from_json(json_object(raw_forking, "forking"))
            if raw_forking is not None
            else None
        )
        if forking is not None and forking.enabled and forking.fork_loss_weight != 1.0:
            from dataclasses import replace as _replace_dc

            rloo_options = _replace_dc(rloo_options, fork_loss_weight=forking.fork_loss_weight)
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
            rewards=rewards,
            forking=forking,
            rloo_options=rloo_options,
            checkpoint_every_rounds=checkpoint_every_rounds,
            checkpoint_archive_every_rounds=checkpoint_archive_every_rounds,
            async_pipeline_lag=async_pipeline_lag,
            restart_fraction=restart_fraction,
            restart_bank_size=restart_bank_size,
        )

    @property
    def rollout_concurrency(self) -> int:
        return self.rollout.concurrency

    def optimizer_configuration(self) -> JSONObject:
        return self.optimizer.to_json()

    def to_event_fields(self) -> JSONObject:
        return {
            "rounds": self.rounds,
            "groups_per_round": self.groups_per_round,
            "group_size": self.group_size,
            "training_seed": str(self.training_seed),
            "character": self.engine.character,
            "ascension": self.engine.ascension,
            "rollout_characters": list(self.rollout_characters),
            "rollout_ascensions": dict(self.rollout_ascensions),
            "curriculum": self.curriculum.to_json() if self.curriculum is not None else None,
            "rewards": self.rewards.to_json(),
            "forking": self.forking.to_json() if self.forking is not None else None,
            "rollout_concurrency": self.rollout.concurrency,
            "restart_fraction": self.restart_fraction,
            "async_pipeline_lag": self.async_pipeline_lag,
            "training_memory_budget_mib": self.training_memory_budget_mib,
            **self.optimizer.to_event_fields(),
            **self.rloo_options.to_event_fields(),
        }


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
