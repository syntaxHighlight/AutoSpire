"""Validation for scene-model and synchronous training configurations."""

import os
from dataclasses import dataclass
from fractions import Fraction
from math import isfinite
from pathlib import Path
from re import Match, fullmatch, sub
from typing import Literal, TypeGuard, cast

from ruamel.yaml import YAML
from ruamel.yaml.error import YAMLError

from autospire.engine import STANDARD_ACT_POOL
from autospire.json_types import JSONObject, JSONValue, json_object, load_json
from autospire.rng import EXACT_RNG_MODE, NATIVE_RNG_IMPLEMENTATION, require_rng_mode

type Precision = Literal["float32", "bfloat16"]

MOONLIGHT_MUON_KIND = "moonlight-muon"
DEFAULT_TRAINING_MEMORY_BUDGET_MIB = 12_288
MIN_ADAM_EPSILON = float.fromhex("0x1p-126")
DEFAULT_CHARACTER_EXPERT_CHARACTERS = ("Ironclad", "Silent", "Defect", "Regent", "Necrobinder", "Fool")
_PLAYABLE_CHARACTERS = frozenset(DEFAULT_CHARACTER_EXPERT_CHARACTERS)


def normalize_character_name(value: str) -> str:
    return value.strip().upper().removeprefix("CHARACTER.")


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
    # Leave headroom for CUDA context, overlapping Actor graphs, and allocator segments.
    total_mib = cuda.get_device_properties(device).total_memory >> 20
    return total_mib * 85 // 100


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


def read_config(path: Path) -> JSONObject:
    if path.suffix.lower() == ".json":
        return json_object(load_json(path.read_bytes()), str(path))
    try:
        value: object = YAML(typ="safe", pure=True).load(path)
        if not _is_config_value(value):
            raise ValueError(f"{path} must use string keys and JSON-compatible values")
    except YAMLError as error:
        raise ValueError(f"Invalid configuration {path}\n{error}") from error
    except RecursionError as error:
        raise ValueError(f"{path} contains cyclic aliases or too many nested values") from error
    return json_object(value, str(path))


DEFAULT_CRITIC_BINS = 51


@dataclass(frozen=True, slots=True)
class CriticConfig:
    layers: int = 1
    readout_hidden_width: int | None = None
    readout_layers: int = 1
    bins: int = DEFAULT_CRITIC_BINS

    def __post_init__(self) -> None:
        if type(self.layers) is not int or self.layers < 1:
            raise ValueError("critic.layers must be an integer of at least 1")
        if type(self.bins) is not int or self.bins < 2:
            raise ValueError("critic.bins must be an integer of at least 2")

    @classmethod
    def from_json(cls, fields: JSONObject) -> CriticConfig:
        defaults = cls()
        return cls(
            layers=integer(fields, "layers", defaults.layers, minimum=1),
            readout_hidden_width=_optional_integer(fields, "readoutHiddenWidth"),
            readout_layers=integer(fields, "readoutLayers", defaults.readout_layers, minimum=0),
            bins=integer(fields, "bins", defaults.bins, minimum=2),
        )

    def to_json(self) -> JSONObject:
        result: JSONObject = {"layers": self.layers}
        if self.readout_hidden_width is not None:
            result["readoutHiddenWidth"] = self.readout_hidden_width
        if self.readout_layers != 1:
            result["readoutLayers"] = self.readout_layers
        if self.bins != DEFAULT_CRITIC_BINS:
            result["bins"] = self.bins
        return result


DEFAULT_NONCOMBAT_MAP_DEPTH = 2
_CHARACTER_EXPERTS_FIELDS = frozenset({"layers", "sharedWidth", "expertWidth", "characters"})
_MODEL_CONFIG_FIELDS = frozenset({
    "width", "heads", "historySlots", "historyLayers", "sceneLayers", "precision",
    "feedForwardWidth", "critic", "characterExperts", "embeddingWidth", "embeddingPrecision",
    "historyWidth", "historyHeads", "noncombatMapDepth",
    "logitSoftcap",
})


@dataclass(frozen=True, slots=True)
class CharacterExpertsConfig:
    layers: str
    shared_width: int
    expert_width: int
    characters: tuple[str, ...] = DEFAULT_CHARACTER_EXPERT_CHARACTERS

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
        unknown = sorted(set(fields) - _CHARACTER_EXPERTS_FIELDS)
        if unknown:
            raise ValueError(f"Unknown characterExperts fields: {', '.join(unknown)}")
        raw_characters = fields.get("characters")
        if raw_characters is None:
            characters = DEFAULT_CHARACTER_EXPERT_CHARACTERS
        elif not isinstance(raw_characters, list):
            raise ValueError("characterExperts.characters must be a list of character names")
        else:
            parsed: list[str] = []
            for item in raw_characters:
                if not isinstance(item, str):
                    raise ValueError("characterExperts.characters must be a list of character names")
                parsed.append(item)
            characters = tuple(parsed)
        return cls(
            layers=string(fields, "layers"),
            shared_width=integer(fields, "sharedWidth", minimum=1),
            expert_width=integer(fields, "expertWidth", minimum=1),
            characters=characters,
        )

    def to_json(self) -> JSONObject:
        return {
            "layers": self.layers,
            "sharedWidth": self.shared_width,
            "expertWidth": self.expert_width,
            "characters": list(self.characters),
        }


@dataclass(frozen=True, slots=True)
class ModelConfig:
    width: int
    heads: int
    history_slots: int
    history_layers: int
    scene_schedule: str
    precision: Precision = "float32"
    feed_forward_width: int | None = None
    critic: CriticConfig = CriticConfig()
    character_experts: CharacterExpertsConfig | None = None
    embedding_width: int | None = None
    embedding_precision: Precision | None = None
    history_width: int | None = None
    history_heads: int | None = None
    noncombat_map_depth: int = DEFAULT_NONCOMBAT_MAP_DEPTH
    logit_softcap: float | None = None

    def __post_init__(self) -> None:
        actor, successor = parse_scene_schedule(self.scene_schedule)
        object.__setattr__(self, "scene_schedule", f"{actor} | {successor}")
        if self.character_experts is not None and not set(self.character_experts.layers) <= set(actor):
            raise ValueError("characterExperts.layers must be a subset of actor sceneLayers before '|'")
        if type(self.noncombat_map_depth) is not int or self.noncombat_map_depth < 0:
            raise ValueError("noncombatMapDepth must be a nonnegative integer")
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
        unknown = sorted(set(fields) - _MODEL_CONFIG_FIELDS)
        if unknown:
            raise ValueError(f"Unknown model fields: {', '.join(unknown)}")
        width, heads = integer(fields, "width"), integer(fields, "heads")
        history_slots = integer(fields, "historySlots")
        precision = string(fields, "precision", "float32")
        if width % heads or width * max(6, history_slots) > 2**31 - 1:
            raise ValueError("Invalid model width or number of attention heads")
        if precision not in ("float32", "bfloat16"):
            raise ValueError("Unsupported model precision")
        if precision == "bfloat16" and width // heads not in range(8, 65, 8):
            raise ValueError("BF16 attention requires a head width in 8, 16, …, 64")
        history_width = _optional_integer(fields, "historyWidth")
        history_heads = _optional_integer(fields, "historyHeads")
        if ((history_width or width) % (history_heads or heads)
                or (history_width or width) * max(6, history_slots) > 2**31 - 1):
            raise ValueError("historyHeads must divide historyWidth and the history dimensions must fit int32")
        raw_embedding_precision = fields.get("embeddingPrecision")
        embedding_precision: Precision | None
        if raw_embedding_precision is None:
            embedding_precision = None
        elif raw_embedding_precision == "float32":
            embedding_precision = "float32"
        elif raw_embedding_precision == "bfloat16":
            embedding_precision = "bfloat16"
        else:
            raise ValueError("embeddingPrecision must be float32 or bfloat16")
        critic = CriticConfig.from_json(json_object(fields.get("critic"), "critic"))
        character_experts = (
            CharacterExpertsConfig.from_json(json_object(raw_experts, "characterExperts"))
            if (raw_experts := fields.get("characterExperts")) is not None else None
        )
        noncombat_map_depth = integer(fields, "noncombatMapDepth", DEFAULT_NONCOMBAT_MAP_DEPTH, minimum=0)
        if noncombat_map_depth > 2**31 - 1:
            raise ValueError("noncombatMapDepth must fit int32")
        logit_softcap = real(fields, "logitSoftcap") if fields.get("logitSoftcap") is not None else None
        return cls(
            width, heads, history_slots, integer(fields, "historyLayers"), string(fields, "sceneLayers"),
            precision,
            feed_forward_width=_optional_integer(fields, "feedForwardWidth"),
            critic=critic,
            character_experts=character_experts,
            embedding_width=_optional_integer(fields, "embeddingWidth"),
            embedding_precision=embedding_precision,
            history_width=history_width, history_heads=history_heads,
            noncombat_map_depth=noncombat_map_depth,
            logit_softcap=logit_softcap,
        )

    def to_json(self) -> JSONObject:
        result: JSONObject = {
            "width": self.width, "heads": self.heads, "historySlots": self.history_slots,
            "historyLayers": self.history_layers, "sceneLayers": self.scene_schedule,
            "precision": self.precision,
            "noncombatMapDepth": self.noncombat_map_depth,
            "critic": self.critic.to_json(),
        }
        if self.character_experts is not None:
            result["characterExperts"] = self.character_experts.to_json()
        optional = {
            "feedForwardWidth": self.feed_forward_width,
            "embeddingWidth": self.embedding_width, "embeddingPrecision": self.embedding_precision,
            "historyWidth": self.history_width, "historyHeads": self.history_heads,
            "logitSoftcap": self.logit_softcap,
        }
        result.update({key: value for key, value in optional.items() if value is not None})
        return result


def normalize_seed(value: str) -> str:
    return value.strip().upper().replace("O", "0").replace("I", "1")


def _optimizer_configuration(fields: JSONObject) -> JSONObject:
    name = string(fields, "optimizer", "muon")
    if name != "muon":
        raise ValueError("optimizer must be muon")
    rate = real(fields, "learningRate")
    raw_betas = fields.get("adamBetas")
    betas: list[int | float]
    if raw_betas is None:
        betas = [0.9, 0.999]
    elif not isinstance(raw_betas, list) or len(raw_betas) != 2:
        raise ValueError("adamBetas must contain two numbers in [0, 1)")
    else:
        betas = []
        for value in raw_betas:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value < 1:
                raise ValueError("adamBetas must contain two numbers in [0, 1)")
            betas.append(value)
    epsilon = real(fields, "adamEpsilon", 1e-8)
    if not rate:
        raise ValueError("learningRate must be positive")
    if epsilon < MIN_ADAM_EPSILON:
        raise ValueError("adamEpsilon must be at least the smallest positive normal FP32 value")
    momentum = real(fields, "muonMomentum", 0.95)
    if momentum >= 1:
        raise ValueError("muonMomentum must be in [0, 1)")
    critic_lr_multiplier = real(fields, "criticLearningRateMultiplier", 1.0)
    if not critic_lr_multiplier:
        raise ValueError("criticLearningRateMultiplier must be positive")
    result: JSONObject = {
        "kind": MOONLIGHT_MUON_KIND, "learningRate": rate, "beta1": betas[0], "beta2": betas[1],
        "epsilon": epsilon, "biasCorrection": flag(fields, "adamBiasCorrection"),
        "weightDecay": real(fields, "weightDecay", 0.01),
        "momentum": momentum, "nesterov": flag(fields, "muonNesterov", True),
        "nsSteps": integer(fields, "muonNsSteps", 5),
    }
    if critic_lr_multiplier != 1.0:
        result["criticLearningRateMultiplier"] = critic_lr_multiplier

    schedule = string(fields, "learningRateSchedule", "constant")
    warmup = integer(fields, "warmupUpdates", 0, minimum=0)
    if schedule not in ("constant", "linear", "cosine"):
        raise ValueError("learningRateSchedule must be constant, linear or cosine")
    if schedule == "constant":
        if fields.get("decayUpdates") is not None or fields.get("minLearningRateRatio") is not None:
            raise ValueError("decayUpdates and minLearningRateRatio require a linear or cosine learningRateSchedule")
    else:
        decay = integer(fields, "decayUpdates")
        floor = real(fields, "minLearningRateRatio", 0)
        if floor > 1:
            raise ValueError("minLearningRateRatio must be in [0, 1]")
        result.update(decayUpdates=decay, minLearningRateRatio=floor)
    if warmup or schedule != "constant":
        result.update(learningRateSchedule=schedule, warmupUpdates=warmup)
    return result


@dataclass(frozen=True, slots=True)
class RoleSamplingConfig:
    exploration_fraction: float = 0.25
    groups_per_window: int = 8

    @classmethod
    def from_json(cls, fields: JSONObject) -> RoleSamplingConfig:
        defaults = cls()
        exploration = real(fields, "explorationFraction", defaults.exploration_fraction)
        if not 0 < exploration <= 1:
            raise ValueError("curriculum.roleSampling.explorationFraction must be in (0, 1]")
        return cls(exploration, integer(fields, "groupsPerWindow", defaults.groups_per_window, minimum=2))

    def to_json(self) -> JSONObject:
        return {"explorationFraction": self.exploration_fraction, "groupsPerWindow": self.groups_per_window}


@dataclass(frozen=True, slots=True)
class CurriculumConfig:
    max_ascension: int
    promotion_win_rate: float
    retention_fraction: float
    frontier_min_fraction: float
    consecutive_passes: int
    role_sampling: RoleSamplingConfig | None = None

    @classmethod
    def from_json(cls, fields: JSONObject, initial_ascension: int) -> CurriculumConfig:
        maximum = integer(fields, "maxAscension", 10, minimum=0)
        if not initial_ascension <= maximum <= 10:
            raise ValueError("curriculum.maxAscension must be in 0..10 and at least the initial ascension")
        promotion = real(fields, "promotionWinRate")
        if not 0 < promotion <= 1:
            raise ValueError("curriculum.promotionWinRate must be in (0, 1]")
        retention = real(fields, "retentionFraction", 0.25)
        if not 0 < retention < 1:
            raise ValueError("curriculum.retentionFraction must be in (0, 1)")
        frontier = real(fields, "frontierMinFraction", 0.5)
        if not 0 < frontier < 1:
            raise ValueError("curriculum.frontierMinFraction must be in (0, 1)")
        if Fraction(str(frontier)) + Fraction(str(retention)) > 1:
            raise ValueError("curriculum.frontierMinFraction and retentionFraction must sum to at most 1")
        role_sampling = None
        if (sampling_fields := fields.get("roleSampling")) is not None:
            role_sampling = RoleSamplingConfig.from_json(json_object(sampling_fields, "curriculum.roleSampling"))
        return cls(maximum, promotion, retention, frontier, integer(fields, "consecutivePasses", 2), role_sampling)

    def to_json(self) -> JSONObject:
        result: JSONObject = {
            "maxAscension": self.max_ascension, "promotionWinRate": self.promotion_win_rate,
            "retentionFraction": self.retention_fraction, "frontierMinFraction": self.frontier_min_fraction,
            "consecutivePasses": self.consecutive_passes,
        }
        if self.role_sampling is not None:
            result["roleSampling"] = self.role_sampling.to_json()
        return result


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
    "rounds", "groupsPerRound", "groupSize", "trainingSeed", "bootstrapRounds", "rlooEveryRounds", "gaeHorizon",
    "rolloutCharacters", "curriculum", "rolloutConcurrency", "rolloutBatchSize", "rolloutBatchWaitMilliseconds",
    "rolloutBatchWorkLimit", "onlineMaximumInFlight", "trainingMemoryBudgetMiB", "behaviorLogProbabilityTolerance",
    "optimizer", "learningRate", "criticLearningRateMultiplier", "adamBetas", "adamEpsilon", "adamBiasCorrection",
    "muonMomentum", "muonNesterov", "muonNsSteps", "weightDecay", "maxGradNorm", "learningRateSchedule",
    "warmupUpdates", "decayUpdates", "minLearningRateRatio", "policyReduction", "advantageNormFloor",
    "combatEntropyWeight", "betweenCombatEntropyWeight", "criticValueWeight", "criticValueReduction",
    "combatLambda", "betweenCombatLambda", "differenceWeight", "differenceGradCap", "sceneEncoderEmaDecay",
    "engine", "evaluation",
})


def credit_mode(round_index: int, bootstrap_rounds: int, rloo_every_rounds: int) -> Literal["rloo", "gae"]:
    """Select a batch from its one-based round number, including after a restart."""
    if type(round_index) is not int or round_index < 1:
        raise ValueError("round_index must be a positive integer")
    if type(bootstrap_rounds) is not int or bootstrap_rounds < 0:
        raise ValueError("bootstrapRounds must be a nonnegative integer")
    if type(rloo_every_rounds) is not int or rloo_every_rounds < 0:
        raise ValueError("rlooEveryRounds must be a nonnegative integer")
    offset = round_index - bootstrap_rounds
    return "rloo" if offset <= 0 or (rloo_every_rounds and offset % rloo_every_rounds == 0) else "gae"


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    fields: JSONObject
    engine: JSONObject
    evaluation: JSONObject | None
    training_memory_budget_mib: int
    rollout_characters: tuple[str, ...]
    curriculum: CurriculumConfig | None
    bootstrap_rounds: int
    rloo_every_rounds: int
    gae_horizon: int

    @classmethod
    def from_json(cls, fields: JSONObject) -> TrainingConfig:
        unknown = sorted(set(fields) - _TRAINING_CONFIG_FIELDS)
        if unknown:
            raise ValueError(f"Unknown training fields: {', '.join(unknown)}")
        engine = json_object(fields.get("engine"), "engine")
        mode = require_rng_mode(engine.get("rngMode", EXACT_RNG_MODE))
        if engine.get("rngImplementation", NATIVE_RNG_IMPLEMENTATION) != NATIVE_RNG_IMPLEMENTATION:
            raise ValueError("Unsupported RNG implementation")
        act_pool = string(engine, "actPool", STANDARD_ACT_POOL)
        if act_pool != STANDARD_ACT_POOL:
            raise ValueError(f"engine.actPool must be {STANDARD_ACT_POOL}")
        engine = {
            **engine, "actPool": act_pool, "rngMode": mode,
            "rngImplementation": NATIVE_RNG_IMPLEMENTATION,
        }
        evaluation = fields.get("evaluation")
        integer(fields, "rounds")
        integer(fields, "groupsPerRound")
        integer(fields, "groupSize", minimum=2)
        integer(fields, "rolloutConcurrency")
        bootstrap_rounds = integer(fields, "bootstrapRounds", 0, minimum=0)
        rloo_every_rounds = integer(fields, "rlooEveryRounds", 1, minimum=0)
        gae_horizon = integer(fields, "gaeHorizon", 192)
        if not real(fields, "criticValueWeight", 0.5):
            raise ValueError("criticValueWeight must be positive")
        if real(fields, "sceneEncoderEmaDecay", 0.98) >= 1:
            raise ValueError("sceneEncoderEmaDecay must be in [0, 1)")
        memory_budget_mib = _training_budget_mib(fields)
        if integer(fields, "trainingSeed", minimum=0) >= 2**64:
            raise ValueError("trainingSeed exceeds the unsigned 64-bit range")
        for key in ("rolloutBatchSize", "rolloutBatchWorkLimit", "onlineMaximumInFlight"):
            if fields.get(key) is not None:
                integer(fields, key)
        if fields.get("rolloutBatchWaitMilliseconds") is not None:
            integer(fields, "rolloutBatchWaitMilliseconds", minimum=0)
        real(fields, "differenceWeight", 0.0)
        real(fields, "differenceGradCap", 0.2)
        if not real(fields, "behaviorLogProbabilityTolerance"):
            raise ValueError("behaviorLogProbabilityTolerance must be positive")
        _optimizer_configuration(fields)
        for key in ("fork", "character", "locale"):
            string(engine, key)
        ascension = _optional_integer(engine, "ascension", minimum=0)
        if ascension is not None and ascension > 10:
            raise ValueError("ascension must be in 0..10")
        integer(engine, "decisionBudget")
        if real(engine, "timeoutSeconds") <= 0:
            raise ValueError("timeoutSeconds must be positive")
        evaluation_object = None
        if evaluation is not None:
            evaluation_object = json_object(evaluation, "evaluation")
            integer(evaluation_object, "everyRounds")
            flag(evaluation_object, "greedy", True)
            seeds: JSONValue = evaluation_object.get("seeds")
            if isinstance(seeds, dict):
                prefix = string(seeds, "prefix")
                count = integer(seeds, "count")
                seeds = [f"{prefix}{index:02d}" for index in range(1, count + 1)]
                evaluation_object = {**evaluation_object, "seeds": seeds}
            if not isinstance(seeds, list) or not seeds or not all(isinstance(seed, str) for seed in seeds):
                raise ValueError("evaluation.seeds must be a nonempty seed list or an object with prefix and count")
            normalized = [normalize_seed(seed) for seed in cast(list[str], seeds)]
            if len(normalized) != len(set(normalized)) or any(not seed or seed.startswith(("GRP-", "GAE-")) for seed in normalized):
                raise ValueError("evaluation.seeds need distinct nonempty held-out seeds")
        characters = _rollout_characters(fields.get("rolloutCharacters"), string(engine, "character"))
        curriculum = None
        if (curriculum_fields := fields.get("curriculum")) is not None:
            if evaluation_object is None:
                raise ValueError("curriculum requires a configured evaluation")
            curriculum = CurriculumConfig.from_json(json_object(curriculum_fields, "curriculum"), ascension or 0)
        return cls(
            fields, engine, evaluation_object, memory_budget_mib, characters, curriculum,
            bootstrap_rounds, rloo_every_rounds, gae_horizon,
        )

    @property
    def engine_ascension(self) -> int | None:
        return _optional_integer(self.engine, "ascension", minimum=0)

    def credit_mode(self, round_index: int) -> Literal["rloo", "gae"]:
        return credit_mode(round_index, self.bootstrap_rounds, self.rloo_every_rounds)

    def optimizer_configuration(self) -> JSONObject:
        return _optimizer_configuration(self.fields)
