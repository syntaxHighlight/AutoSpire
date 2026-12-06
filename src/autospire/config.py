"""Validation and identity for the current scene-model and RLOO configuration."""

from dataclasses import dataclass
from fractions import Fraction
from math import isfinite
from pathlib import Path
from re import Match, fullmatch, sub
from typing import Literal, TypeGuard, cast

from ruamel.yaml import YAML
from ruamel.yaml.error import YAMLError

from autospire.engine import ACT_POOLS, STANDARD_ACT_POOL
from autospire.identity import content_id
from autospire.json_types import JSONObject, JSONValue, json_object, load_json
from autospire.rng import EXACT_RNG_MODE, NATIVE_RNG_IMPLEMENTATION, require_rng_mode

type Precision = Literal["float32", "bfloat16"]
type EmbeddingNormalization = Literal["none", "rmsnorm"]

RECIPE_MODEL_ARCHITECTURE = "recipe-swiglu-rmsnorm-mingru-scene-encoder-v7"
MOONLIGHT_MUON_KIND = "moonlight-muon"
DEFAULT_TRAINING_MEMORY_BUDGET_MIB = 12_288
MIN_ADAM_EPSILON = float.fromhex("0x1p-126")
_PLAYABLE_CHARACTERS = frozenset({"Ironclad", "Silent", "Defect", "Regent", "Necrobinder"})


def default_feed_forward_width(width: int) -> int:
    return 4 * width


def scene_feed_forward_width(width: int, requested: int | None) -> int:
    if requested is not None:
        return requested
    tile = 32 if width % 32 == 0 else 1
    return tile * round(2 * default_feed_forward_width(width) / (3 * tile))


def parse_scene_schedule(schedule: str) -> tuple[str, str]:
    def expand(match: Match[str]) -> str:
        first, last = map(ord, match.groups())
        if first > last:
            raise ValueError("sceneLayers ranges must be ascending, as in [A-D]")
        return "".join(map(chr, range(first, last + 1)))

    expanded = sub(r"\[([A-Z])-([A-Z])\]", expand, "".join(schedule.split()))
    actor, _, successor = expanded.partition("|")
    if not fullmatch(r"[A-Z]+", actor) or not fullmatch(r"[A-Z]+", successor):
        raise ValueError(
            "sceneLayers must contain uppercase layer letters or ranges such as [A-D] on both sides of one '|'"
        )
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
        raise ValueError(f"{key} must be a boolean")  # noqa: TRY004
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


@dataclass(frozen=True, slots=True)
class CriticConfig:
    layers: int = 1
    readout_hidden_width: int | None = None
    readout_layers: int = 1

    @classmethod
    def from_json(cls, fields: JSONObject) -> CriticConfig:
        defaults = cls()
        return cls(
            layers=integer(fields, "layers", defaults.layers, minimum=0),
            readout_hidden_width=_optional_integer(fields, "readoutHiddenWidth"),
            readout_layers=integer(fields, "readoutLayers", defaults.readout_layers, minimum=0),
        )

    def to_json(self) -> JSONObject:
        result: JSONObject = {"layers": self.layers}
        if self.readout_hidden_width is not None:
            result["readoutHiddenWidth"] = self.readout_hidden_width
        if self.readout_layers != 1:
            result["readoutLayers"] = self.readout_layers
        return result


@dataclass(frozen=True, slots=True)
class SceneCompressionConfig:
    width: int | None = None
    heads: int | None = None
    layers: int = 2
    sharing: Literal["shared", "perGroup"] = "shared"

    def dimensions(self, scene_width: int, scene_heads: int) -> tuple[int, int]:
        return (
            scene_width if self.width is None else self.width,
            scene_heads if self.heads is None else self.heads,
        )

    @classmethod
    def from_json(cls, fields: JSONObject, scene_width: int, scene_heads: int, precision: Precision) -> SceneCompressionConfig:
        unknown = fields.keys() - {"width", "heads", "layers", "sharing"}
        if unknown:
            raise ValueError(f"Unknown compression fields: {', '.join(sorted(unknown))}")
        defaults = cls()
        sharing = string(fields, "sharing", defaults.sharing)
        if sharing not in ("shared", "perGroup"):
            raise ValueError("compression sharing must be shared or perGroup")
        result = cls(
            width=_optional_integer(fields, "width"),
            heads=_optional_integer(fields, "heads"),
            layers=integer(fields, "layers", defaults.layers),
            sharing=sharing,
        )
        width, heads = result.dimensions(scene_width, scene_heads)
        if max(width, heads, result.layers) > 2**31 - 1:
            raise ValueError("compression width, heads and layers must fit int32")
        if width % heads:
            raise ValueError("compression heads must divide compression width")
        if precision == "bfloat16" and width // heads not in range(8, 65, 8):
            raise ValueError("BF16 compression attention requires a head width in 8, 16, …, 64")
        return result

    def to_json(self, scene_width: int, scene_heads: int) -> JSONObject:
        width, heads = self.dimensions(scene_width, scene_heads)
        return {"width": width, "heads": heads, "layers": self.layers, "sharing": self.sharing}


DEFAULT_SCENE_COMPRESSION = SceneCompressionConfig()


@dataclass(frozen=True, slots=True)
class ModelConfig:
    width: int
    heads: int
    history_slots: int
    history_layers: int
    scene_schedule: str
    precision: Precision = "float32"
    feed_forward_width: int | None = None
    critic: CriticConfig | None = None
    embedding_width: int | None = None
    embedding_precision: Precision | None = None
    embedding_normalization: EmbeddingNormalization = "none"
    history_width: int | None = None
    history_heads: int | None = None
    compression: SceneCompressionConfig = DEFAULT_SCENE_COMPRESSION

    def __post_init__(self) -> None:
        actor, successor = parse_scene_schedule(self.scene_schedule)
        object.__setattr__(self, "scene_schedule", f"{actor} | {successor}")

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
        embedding_precision = fields.get("embeddingPrecision")
        embedding_normalization = string(fields, "embeddingNormalization", "none")
        if embedding_precision is not None and embedding_precision not in ("float32", "bfloat16"):
            raise ValueError("embeddingPrecision must be float32 or bfloat16")
        if embedding_normalization not in ("none", "rmsnorm"):
            raise ValueError("embeddingNormalization must be none or rmsnorm")
        critic = fields.get("critic")
        compression = fields.get("compression")
        return cls(
            width, heads, history_slots, integer(fields, "historyLayers"), string(fields, "sceneLayers"),
            precision,
            feed_forward_width=_optional_integer(fields, "feedForwardWidth"),
            critic=CriticConfig.from_json(json_object(critic, "critic")) if critic is not None else None,
            embedding_width=_optional_integer(fields, "embeddingWidth"),
            embedding_precision=embedding_precision, embedding_normalization=embedding_normalization,
            history_width=history_width, history_heads=history_heads,
            compression=SceneCompressionConfig.from_json(
                {} if compression is None else json_object(compression, "compression"), width, heads, precision,
            ),
        )

    def to_json(self) -> JSONObject:
        result: JSONObject = {
            "width": self.width, "heads": self.heads, "historySlots": self.history_slots,
            "historyLayers": self.history_layers, "sceneLayers": self.scene_schedule,
            "precision": self.precision,
            "compression": self.compression.to_json(self.width, self.heads),
        }
        optional = {
            "feedForwardWidth": self.feed_forward_width,
            "embeddingWidth": self.embedding_width, "embeddingPrecision": self.embedding_precision,
            "historyWidth": self.history_width, "historyHeads": self.history_heads,
        }
        result.update({key: value for key, value in optional.items() if value is not None})
        if self.embedding_normalization != "none":
            result["embeddingNormalization"] = self.embedding_normalization
        if self.critic is not None:
            result["critic"] = self.critic.to_json()
        return result


_EXECUTION_OPTIONS = frozenset({
    "rounds", "rolloutConcurrency", "rolloutBatchWaitMilliseconds",
    "rolloutBatchSize", "rolloutBatchWorkLimit", "onlineMaximumInFlight",
    "adaptiveRollout", "profileDeviceMemory", "mlxCacheLimitMiB",
    "trainingMemoryBudgetMiB", "behaviorLogProbabilityTolerance", "maxPolicyLag",
})

_TRAINING_IDENTITY_DEFAULTS: JSONObject = {
    "adamBetas": [0.9, 0.999], "adamEpsilon": 1e-8, "adamBiasCorrection": False,
    "muonMomentum": 0.95, "muonNesterov": True, "muonNsSteps": 5,
    "learningRateSchedule": "constant", "warmupUpdates": 0, "minLearningRateRatio": 0,
    "criticValueReduction": "perDecision", "criticWarmupRounds": 0, "sceneEncoderEmaDecay": 0.98,
}


def normalize_seed(value: str) -> str:
    return value.strip().upper().replace("O", "0").replace("I", "1")


def _optimizer_configuration(fields: JSONObject) -> JSONObject:
    name = string(fields, "optimizer", "adam")
    rate = real(fields, "learningRate")
    betas = fields.get("adamBetas")
    if betas is None:
        betas = [0.9, 0.999]
    if (not isinstance(betas, list) or len(betas) != 2
            or any(type(value) not in (int, float) or not 0 <= value < 1 for value in betas)):
        raise ValueError("adamBetas must contain two numbers in [0, 1)")
    epsilon = real(fields, "adamEpsilon", 1e-8)
    if not rate:
        raise ValueError("learningRate must be positive")
    if epsilon < MIN_ADAM_EPSILON:
        raise ValueError("adamEpsilon must be at least the smallest positive normal FP32 value")
    result: JSONObject = {
        "kind": name, "learningRate": rate, "beta1": betas[0], "beta2": betas[1],
        "epsilon": epsilon, "biasCorrection": flag(fields, "adamBiasCorrection"),
    }
    if name == "muon":
        momentum = real(fields, "muonMomentum", 0.95)
        if momentum >= 1:
            raise ValueError("muonMomentum must be in [0, 1)")
        result.update({
            "kind": MOONLIGHT_MUON_KIND,
            "weightDecay": real(fields, "weightDecay", 0.01),
            "momentum": momentum, "nesterov": flag(fields, "muonNesterov", True),
            "nsSteps": integer(fields, "muonNsSteps", 5),
        })
    elif name != "adam":
        raise ValueError("optimizer must be adam or muon")
    elif any(fields.get(key) is not None for key in (
        "muonMomentum", "muonNesterov", "muonNsSteps", "weightDecay",
    )):
        raise ValueError("Muon and companion AdamW settings require optimizer: muon")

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


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    fields: JSONObject
    engine: JSONObject
    evaluation: JSONObject | None
    training_memory_budget_mib: int
    rollout_characters: tuple[str, ...]
    curriculum: CurriculumConfig | None

    @classmethod
    def from_json(cls, fields: JSONObject) -> TrainingConfig:
        engine = json_object(fields.get("engine"), "engine")
        mode = require_rng_mode(engine.get("rngMode", EXACT_RNG_MODE))
        if engine.get("rngImplementation", NATIVE_RNG_IMPLEMENTATION) != NATIVE_RNG_IMPLEMENTATION:
            raise ValueError("Unsupported RNG implementation")
        act_pool = string(engine, "actPool", STANDARD_ACT_POOL)
        if act_pool not in ACT_POOLS:
            raise ValueError("Invalid engine actPool")
        engine = {**engine, "actPool": act_pool, "rngMode": mode, "rngImplementation": NATIVE_RNG_IMPLEMENTATION}
        evaluation = fields.get("evaluation")
        for key in ("rounds", "groupsPerRound", "rolloutConcurrency"):
            integer(fields, key)
        integer(fields, "maxPolicyLag", 0, minimum=0)
        if real(fields, "sceneEncoderEmaDecay", 0.98) >= 1:
            raise ValueError("sceneEncoderEmaDecay must be in [0, 1)")
        memory_budget_mib = integer(fields, "trainingMemoryBudgetMiB", DEFAULT_TRAINING_MEMORY_BUDGET_MIB)
        integer(fields, "groupSize", minimum=2)
        if integer(fields, "trainingSeed", minimum=0) >= 2**64:
            raise ValueError("trainingSeed exceeds the unsigned 64-bit range")
        for key in ("rolloutBatchSize", "rolloutBatchWorkLimit", "onlineMaximumInFlight"):
            if fields.get(key) is not None:
                integer(fields, key)
        for key in ("rolloutBatchWaitMilliseconds", "mlxCacheLimitMiB"):
            if fields.get(key) is not None:
                integer(fields, key, minimum=0)
        flag(fields, "profileDeviceMemory")
        real(fields, "differenceWeight")
        if not real(fields, "behaviorLogProbabilityTolerance"):
            raise ValueError("behaviorLogProbabilityTolerance must be positive")
        _optimizer_configuration(fields)
        if (adaptive := fields.get("adaptiveRollout")) is not None:
            settings = json_object(adaptive, "adaptiveRollout")
            integer(settings, "peakMLXBudgetMiB")
            if real(settings, "queueWaitBudgetMilliseconds") <= 0:
                raise ValueError("queueWaitBudgetMilliseconds must be positive")
        for key in ("fork", "dotnet", "character", "locale"):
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
            seeds: JSONValue = evaluation_object.get("seeds")
            if isinstance(seeds, dict):
                prefix = string(seeds, "prefix")
                count = integer(seeds, "count")
                seeds = [f"{prefix}{index:02d}" for index in range(1, count + 1)]
                evaluation_object = {**evaluation_object, "seeds": seeds}
            if not isinstance(seeds, list) or not seeds or not all(isinstance(seed, str) for seed in seeds):
                raise ValueError("evaluation.seeds must be a nonempty seed list or an object with prefix and count")
            normalized = [normalize_seed(seed) for seed in cast(list[str], seeds)]
            if len(normalized) != len(set(normalized)) or any(not seed or seed.startswith("GRP-") for seed in normalized):
                raise ValueError("evaluation.seeds need distinct nonempty held-out seeds")
        characters = _rollout_characters(fields.get("rolloutCharacters"), string(engine, "character"))
        curriculum = None
        if (curriculum_fields := fields.get("curriculum")) is not None:
            if act_pool != STANDARD_ACT_POOL or evaluation_object is None:
                raise ValueError("curriculum requires standard_unlocked and a configured evaluation")
            curriculum = CurriculumConfig.from_json(json_object(curriculum_fields, "curriculum"), ascension or 0)
        return cls(fields, engine, evaluation_object, memory_budget_mib, characters, curriculum)

    @property
    def engine_ascension(self) -> int | None:
        return _optional_integer(self.engine, "ascension", minimum=0)

    @property
    def max_policy_lag(self) -> int:
        return integer(self.fields, "maxPolicyLag", 0, minimum=0)

    def experiment_id(self, model: ModelConfig) -> str:
        contract: JSONObject = {key: value for key, value in self.fields.items() if key not in _EXECUTION_OPTIONS and value is not None}
        for key, default in _TRAINING_IDENTITY_DEFAULTS.items():
            if contract.get(key) == default:
                del contract[key]
        if model.critic is not None:
            shared = real(contract, "criticCreditWeight", 0.5)
            for key in ("combatCreditWeight", "betweenCombatCreditWeight"):
                if contract.get(key) == shared:
                    del contract[key]
        contract["engine"] = self.engine
        if self.rollout_characters == (self.engine["character"],):
            contract.pop("rolloutCharacters", None)
        else:
            contract["rolloutCharacters"] = list(self.rollout_characters)
        if self.curriculum is not None:
            contract["curriculum"] = self.curriculum.to_json()
        if self.evaluation is not None:
            contract["evaluation"] = self.evaluation
        if string(contract, "optimizer", "adam") == "adam":
            contract.pop("optimizer", None)
        else:
            contract["optimizer"] = MOONLIGHT_MUON_KIND
            contract["weightDecay"] = real(contract, "weightDecay", 0.01)
        contract["trainingSeed"] = str(integer(contract, "trainingSeed", minimum=0))
        identity: JSONObject = {
            "model": model.to_json(), "model_input": "recipe-scene-input-v1",
            "model_architecture": RECIPE_MODEL_ARCHITECTURE, "training": contract,
            "score_target": "remaining-progress-v1",
        }
        if model.critic is not None:
            identity["critic_target"] = "combat-bootstrap-survival-v1"
        return content_id("rloo-experiment-v1", identity)

    def optimizer_configuration(self) -> JSONObject:
        return _optimizer_configuration(self.fields)
