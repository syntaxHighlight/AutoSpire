"""Validation and identity for the current scene-model and RLOO configuration."""

from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Literal, TypeGuard, cast

from ruamel.yaml import YAML
from ruamel.yaml.error import YAMLError

from autospire.identity import content_id
from autospire.json_types import JSONObject, JSONValue, json_object, load_json
from autospire.rng import EXACT_RNG_MODE, NATIVE_RNG_IMPLEMENTATION, require_rng_mode

type Precision = Literal["float32", "bfloat16"]
type FieldProjection = Literal["dense", "gather"]
type EmbeddingNormalization = Literal["none", "rmsnorm"]

RECIPE_MODEL_ARCHITECTURE = "recipe-swiglu-rmsnorm-mingru-scene-prefix-v1"
DEFAULT_TRAINING_MEMORY_BUDGET_MIB = 12_288
MIN_ADAM_EPSILON = float.fromhex("0x1p-126")


def default_feed_forward_width(width: int) -> int:
    return 4 * width


def scene_feed_forward_width(width: int, requested: int | None) -> int:
    if requested is not None:
        return requested
    tile = 32 if width % 32 == 0 else 1
    return tile * round(2 * default_feed_forward_width(width) / (3 * tile))


def readout_hidden_widths(width: int, hidden_width: int | None, layers: int | None) -> tuple[int, ...]:
    depth = int(hidden_width is not None) if layers is None else layers
    return (width if hidden_width is None else hidden_width,) * depth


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


def flag(fields: JSONObject, key: str, default: bool = False) -> bool:
    value = fields.get(key)
    if value is None:
        return default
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
    width: int = 64
    heads: int = 2
    layers: int = 1
    hidden_width: int = 128
    transformer_feed_forward_width: int | None = None
    readout_hidden_width: int | None = None
    readout_layers: int = 1

    @classmethod
    def from_json(cls, fields: JSONObject) -> CriticConfig:
        defaults = cls()
        width = integer(fields, "width", defaults.width)
        heads = integer(fields, "heads", defaults.heads)
        layers = integer(fields, "layers", defaults.layers, minimum=0)
        if width % heads:
            raise ValueError("critic.heads must divide critic.width")
        return cls(
            width, heads, layers, integer(fields, "hiddenWidth", defaults.hidden_width),
            transformer_feed_forward_width=_optional_integer(fields, "transformerFeedForwardWidth"),
            readout_hidden_width=_optional_integer(fields, "readoutHiddenWidth"),
            readout_layers=integer(fields, "readoutLayers", defaults.readout_layers, minimum=0),
        )

    def to_json(self) -> JSONObject:
        result: JSONObject = {"width": self.width, "heads": self.heads, "layers": self.layers,
                              "hiddenWidth": self.hidden_width}
        if self.transformer_feed_forward_width is not None:
            result["transformerFeedForwardWidth"] = self.transformer_feed_forward_width
        if self.readout_hidden_width is not None:
            result["readoutHiddenWidth"] = self.readout_hidden_width
        if self.readout_layers != 1:
            result["readoutLayers"] = self.readout_layers
        return result


@dataclass(frozen=True, slots=True)
class ModelConfig:
    width: int
    heads: int
    history_slots: int
    history_layers: int
    scene_layers: int
    precision: Precision = "float32"
    field_projection: FieldProjection = "dense"
    feed_forward_width: int | None = None
    critic: CriticConfig | None = None
    embedding_width: int | None = None
    embedding_precision: Precision | None = None
    embedding_normalization: EmbeddingNormalization = "none"
    history_width: int | None = None
    history_heads: int | None = None
    history_feed_forward_width: int | None = None
    policy_head_hidden_width: int | None = None
    policy_head_layers: int | None = None
    successor_head_hidden_width: int | None = None
    successor_head_layers: int | None = None

    @classmethod
    def from_json(cls, fields: JSONObject) -> ModelConfig:
        width, heads = integer(fields, "width"), integer(fields, "heads")
        history_slots = integer(fields, "historySlots")
        precision = string(fields, "precision", "float32")
        field_projection = string(fields, "fieldProjection", "dense")
        if width % heads or width * max(6, history_slots) > 2**31 - 1:
            raise ValueError("Invalid model width or number of attention heads")
        if precision not in ("float32", "bfloat16"):
            raise ValueError("Unsupported model precision")
        if precision == "bfloat16" and width // heads not in range(8, 65, 8):
            raise ValueError("BF16 attention requires a head width in 8, 16, …, 64")
        if field_projection not in ("dense", "gather"):
            raise ValueError("fieldProjection must be dense or gather")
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
        return cls(
            width, heads, history_slots, integer(fields, "historyLayers"), integer(fields, "sceneLayers"),
            precision, field_projection,
            feed_forward_width=_optional_integer(fields, "feedForwardWidth"),
            critic=CriticConfig.from_json(json_object(critic, "critic")) if critic is not None else None,
            embedding_width=_optional_integer(fields, "embeddingWidth"),
            embedding_precision=embedding_precision, embedding_normalization=embedding_normalization,
            history_width=history_width, history_heads=history_heads,
            history_feed_forward_width=_optional_integer(fields, "historyFeedForwardWidth"),
            policy_head_hidden_width=_optional_integer(fields, "policyHeadHiddenWidth"),
            policy_head_layers=_optional_integer(fields, "policyHeadLayers", minimum=0),
            successor_head_hidden_width=_optional_integer(fields, "successorHeadHiddenWidth"),
            successor_head_layers=_optional_integer(fields, "successorHeadLayers", minimum=0),
        )

    def to_json(self) -> JSONObject:
        result: JSONObject = {
            "width": self.width, "heads": self.heads, "historySlots": self.history_slots,
            "historyLayers": self.history_layers, "sceneLayers": self.scene_layers, "precision": self.precision,
        }
        if self.field_projection != "dense":
            result["fieldProjection"] = self.field_projection
        optional = {
            "feedForwardWidth": self.feed_forward_width,
            "embeddingWidth": self.embedding_width, "embeddingPrecision": self.embedding_precision,
            "historyWidth": self.history_width, "historyHeads": self.history_heads,
            "historyFeedForwardWidth": self.history_feed_forward_width,
            "policyHeadHiddenWidth": self.policy_head_hidden_width, "policyHeadLayers": self.policy_head_layers,
            "successorHeadHiddenWidth": self.successor_head_hidden_width, "successorHeadLayers": self.successor_head_layers,
        }
        result.update({key: value for key, value in optional.items() if value is not None})
        if self.embedding_normalization != "none":
            result["embeddingNormalization"] = self.embedding_normalization
        if self.critic is not None:
            result["critic"] = self.critic.to_json()
        return result


_EXECUTION_OPTIONS = frozenset({
    "rounds", "rolloutConcurrency", "rolloutBatchWaitMilliseconds",
    # Execution-only keys include retired settings to preserve experiment identities.
    "rolloutBatchSize", "onlinePreparationBudgetMiB", "trajectoryPreparationBudgetMiB", "trajectoryMemoryBudgetMiB",
    "rolloutBatchWorkLimit", "rolloutProjectionConcurrency", "onlinePreparationConcurrency",
    "onlineMaximumInFlight", "onlineHistoryCacheMiB", "hostColumnCacheMiB",
    "trajectoryPreparationConcurrency", "episodePreparationCacheEntries",
    "multiEpisodeDeviceBatches", "adaptiveRollout", "deviceBatchBudget", "profileDeviceMemory",
    "decisionsPerGradientBlock", "mlxCacheLimitMiB", "mlxMemoryLimitMiB", "trainingMemoryBudgetMiB",
    "behaviorLogProbabilityTolerance", "compileHistoryAdjoint",
    "sceneExecution", "scenePhysicalBudget", "numericCompileCacheEntries", "hostPreparationBackend",
    "prefetchTrainingBatches", "compactSceneRelationBias",
    # Retired Python execution option; existing experiments retain their identities.
    "preparedEvidenceBudgetMiB",
})

_TRAINING_IDENTITY_DEFAULTS: JSONObject = {
    "adamBetas": [0.9, 0.999], "adamEpsilon": 1e-8, "adamBiasCorrection": False,
    "muonMomentum": 0.95, "muonWeightDecay": 0, "muonNesterov": True, "muonNsSteps": 5,
    "learningRateSchedule": "constant", "warmupUpdates": 0, "minLearningRateRatio": 0,
    "criticValueReduction": "perDecision", "criticWarmupRounds": 0,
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
        muon_rate = real(fields, "muonLearningRate")
        momentum = real(fields, "muonMomentum", 0.95)
        if not muon_rate or momentum >= 1:
            raise ValueError("muonLearningRate must be positive and muonMomentum must be in [0, 1)")
        result.update({
            "learningRate": muon_rate, "adamWLearningRate": rate,
            "weightDecay": real(fields, "adamWWeightDecay", 0.01),
            "muonWeightDecay": real(fields, "muonWeightDecay", 0),
            "momentum": momentum, "nesterov": flag(fields, "muonNesterov", True),
            "nsSteps": integer(fields, "muonNsSteps", 5),
        })
    elif name != "adam":
        raise ValueError("optimizer must be adam or muon")
    elif any(fields.get(key) is not None for key in (
        "muonLearningRate", "muonMomentum", "muonWeightDecay", "muonNesterov", "muonNsSteps", "adamWWeightDecay",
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
class TrainingConfig:
    fields: JSONObject
    engine: JSONObject
    evaluation: JSONObject | None
    training_memory_budget_mib: int

    @classmethod
    def from_json(cls, fields: JSONObject) -> TrainingConfig:
        engine = json_object(fields.get("engine"), "engine")
        mode = require_rng_mode(engine.get("rngMode", EXACT_RNG_MODE))
        if engine.get("rngImplementation", NATIVE_RNG_IMPLEMENTATION) != NATIVE_RNG_IMPLEMENTATION:
            raise ValueError("Unsupported RNG implementation")
        engine = {**engine, "rngMode": mode, "rngImplementation": NATIVE_RNG_IMPLEMENTATION}
        evaluation = fields.get("evaluation")
        for key in ("rounds", "groupsPerRound", "rolloutConcurrency"):
            integer(fields, key)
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
        if string(engine, "actPool") not in ("legacy_default", "standard_unlocked", "native_profile"):
            raise ValueError("Invalid engine actPool")
        if engine.get("ascension") is not None and integer(engine, "ascension", minimum=0) > 10:
            raise ValueError("ascension must be in 0..10")
        integer(engine, "decisionBudget")
        if real(engine, "timeoutSeconds") <= 0:
            raise ValueError("timeoutSeconds must be positive")
        evaluation_object = None
        if evaluation is not None:
            evaluation_object = json_object(evaluation, "evaluation")
            integer(evaluation_object, "everyRounds")
            seeds = evaluation_object.get("seeds")
            if not isinstance(seeds, list) or not seeds or not all(isinstance(seed, str) for seed in seeds):
                raise ValueError("evaluation.seeds must provide held-out seeds")
            normalized = [normalize_seed(seed) for seed in cast(list[str], seeds)]
            if len(normalized) != len(set(normalized)) or any(not seed or seed.startswith("GRP-") for seed in normalized):
                raise ValueError("evaluation.seeds need distinct nonempty held-out seeds")
        return cls(fields, engine, evaluation_object, memory_budget_mib)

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
        if string(contract, "optimizer", "adam") == "adam":
            contract.pop("optimizer", None)
        else:
            contract["adamWWeightDecay"] = real(contract, "adamWWeightDecay", 0.01)
        contract["trainingSeed"] = str(integer(contract, "trainingSeed", minimum=0))
        return content_id("rloo-experiment-v1", {
            "model": model.to_json(), "model_input": "recipe-scene-input-v1",
            "model_architecture": RECIPE_MODEL_ARCHITECTURE, "training": contract,
            "score_target": "remaining-progress-v1",
        })

    def optimizer_configuration(self) -> JSONObject:
        return _optimizer_configuration(self.fields)
