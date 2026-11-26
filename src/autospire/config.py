"""Validation and identity for the current scene-model and GRPO configuration."""

from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Literal, cast

from autospire.identity import content_id
from autospire.json_types import JSONObject, json_object, load_json
from autospire.rng import EXACT_RNG_MODE, NATIVE_RNG_IMPLEMENTATION, require_rng_mode

type Precision = Literal["float32", "bfloat16"]
type HistoryArchitecture = Literal["gru", "transformer"]
type FieldProjection = Literal["dense", "gather"]


def integer(fields: JSONObject, key: str, default: int | None = None, *, minimum: int = 1) -> int:
    value = fields.get(key)
    if value is None:
        value = default
    if type(value) is not int or value < minimum:
        raise ValueError(f"{key} must be an integer of at least {minimum}")
    return value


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


def read_config(path: Path) -> JSONObject:
    return json_object(load_json(path.read_bytes()), str(path))


@dataclass(frozen=True, slots=True)
class ModelConfig:
    width: int
    heads: int
    history_slots: int
    history_layers: int
    scene_layers: int
    decoder_layers: int
    precision: Precision = "float32"
    history_architecture: HistoryArchitecture = "transformer"
    field_projection: FieldProjection = "dense"

    @classmethod
    def from_json(cls, fields: JSONObject) -> ModelConfig:
        width, heads = integer(fields, "width"), integer(fields, "heads")
        history_slots = integer(fields, "historySlots")
        precision = string(fields, "precision", "float32")
        architecture = string(fields, "historyArchitecture", "transformer")
        field_projection = string(fields, "fieldProjection", "dense")
        if width % heads or width * max(6, history_slots) > 2**31 - 1:
            raise ValueError("Invalid model width or number of attention heads")
        if precision not in ("float32", "bfloat16") or architecture not in ("gru", "transformer"):
            raise ValueError("Unsupported model precision or history architecture")
        if precision == "bfloat16" and width // heads not in range(8, 65, 8):
            raise ValueError("BF16 attention requires a head width in 8, 16, …, 64")
        if field_projection not in ("dense", "gather"):
            raise ValueError("fieldProjection must be dense or gather")
        return cls(
            width, heads, history_slots, integer(fields, "historyLayers"),
            integer(fields, "sceneLayers"), integer(fields, "decoderLayers"),
            precision, architecture, field_projection,
        )

    def to_json(self) -> JSONObject:
        result: JSONObject = {
            "width": self.width, "heads": self.heads, "historySlots": self.history_slots,
            "historyLayers": self.history_layers, "sceneLayers": self.scene_layers,
            "decoderLayers": self.decoder_layers, "precision": self.precision,
        }
        if self.history_architecture != "transformer":
            result["historyArchitecture"] = self.history_architecture
        if self.field_projection != "dense":
            result["fieldProjection"] = self.field_projection
        return result


_EXECUTION_OPTIONS = frozenset({
    "rounds", "rolloutConcurrency", "rolloutBatchWaitMilliseconds",
    # Execution options in shared Swift training configurations.
    "rolloutBatchSize", "onlinePreparationBudgetMiB", "trajectoryPreparationBudgetMiB", "trajectoryMemoryBudgetMiB",
    "rolloutBatchWorkLimit", "rolloutProjectionConcurrency", "onlinePreparationConcurrency",
    "onlineMaximumInFlight", "onlineHistoryCacheMiB", "hostColumnCacheMiB",
    "trajectoryPreparationConcurrency", "episodePreparationCacheEntries",
    "multiEpisodeDeviceBatches", "adaptiveRollout", "deviceBatchBudget", "profileDeviceMemory",
    "decisionsPerGradientBlock", "mlxCacheLimitMiB", "mlxMemoryLimitMiB",
    "behaviorLogProbabilityTolerance", "compileHistoryAdjoint",
    "sceneExecution", "scenePhysicalBudget", "numericCompileCacheEntries", "hostPreparationBackend",
    "nativeModelColumns", "prefetchTrainingBatches", "compactSceneRelationBias",
    # Retired Python execution option; existing experiments retain their identities.
    "preparedEvidenceBudgetMiB",
})


def normalize_seed(value: str) -> str:
    return value.strip().upper().replace("O", "0").replace("I", "1")


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    fields: JSONObject
    engine: JSONObject
    evaluation: JSONObject | None

    @classmethod
    def from_json(cls, fields: JSONObject) -> TrainingConfig:
        engine = json_object(fields.get("engine"), "engine")
        mode = require_rng_mode(engine.get("rngMode", EXACT_RNG_MODE))
        if engine.get("rngImplementation", NATIVE_RNG_IMPLEMENTATION) != NATIVE_RNG_IMPLEMENTATION:
            raise ValueError("Unsupported RNG implementation")
        engine = {**engine, "rngMode": mode, "rngImplementation": NATIVE_RNG_IMPLEMENTATION}
        evaluation = fields.get("evaluation")
        for key in ("rounds", "groupsPerRound", "rolloutConcurrency", "decisionsPerGradientBlock", "updateEpochs"):
            integer(fields, key)
        integer(fields, "groupSize", minimum=2)
        if integer(fields, "trainingSeed", minimum=0) >= 2**64:
            raise ValueError("trainingSeed exceeds the unsigned 64-bit range")
        for key in (
            "rolloutBatchWorkLimit", "onlineMaximumInFlight", "onlineHistoryCacheMiB", "mlxMemoryLimitMiB",
        ):
            if fields.get(key) is not None:
                integer(fields, key)
        for key in (
            "rolloutBatchWaitMilliseconds", "rolloutProjectionConcurrency", "onlinePreparationConcurrency",
            "hostColumnCacheMiB", "trajectoryPreparationConcurrency", "episodePreparationCacheEntries", "mlxCacheLimitMiB",
        ):
            if fields.get(key) is not None:
                integer(fields, key, minimum=0)
        if string(fields, "hostPreparationBackend", "numpy") not in ("numpy", "numba"):
            raise ValueError("hostPreparationBackend must be numpy or numba")
        scene_execution = string(fields, "sceneExecution", "eager")
        if scene_execution not in ("eager", "compiled"):
            raise ValueError("sceneExecution must be eager or compiled")
        if flag(fields, "compactSceneRelationBias") and scene_execution != "eager":
            raise ValueError("compactSceneRelationBias requires eager scene execution")
        integer(fields, "numericCompileCacheEntries", 16)
        if (physical := fields.get("scenePhysicalBudget")) is not None:
            limits = json_object(physical, "scenePhysicalBudget")
            for key in ("maximumTokens", "maximumAttentionPairs", "maximumSegments", "maximumEdges"):
                if key in limits:
                    integer(limits, key)
        for key in ("multiEpisodeDeviceBatches", "profileDeviceMemory", "compileHistoryAdjoint",
                    "prefetchTrainingBatches"):
            flag(fields, key)
        for key in ("differenceWeight", "klWeight"):
            real(fields, key)
        for key in ("learningRate", "behaviorLogProbabilityTolerance"):
            if real(fields, key) <= 0:
                raise ValueError(f"{key} must be positive")
        if not 0 < real(fields, "clipEpsilon") < 1:
            raise ValueError("clipEpsilon must be in (0, 1)")
        optimizer = string(fields, "optimizer", "adam")
        if optimizer == "muon":
            if real(fields, "muonLearningRate") <= 0:
                raise ValueError("muonLearningRate must be positive")
            real(fields, "adamWWeightDecay", 0.01)
        elif optimizer != "adam" or fields.get("muonLearningRate") is not None or fields.get("adamWWeightDecay") is not None:
            raise ValueError("Invalid optimizer configuration")
        if (raw_limits := fields.get("deviceBatchBudget")) is not None:
            limits = json_object(raw_limits, "deviceBatchBudget")
            for key in limits:
                integer(limits, key)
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
        return cls(fields, engine, evaluation_object)

    def experiment_id(self, model: ModelConfig) -> str:
        contract: JSONObject = {key: value for key, value in self.fields.items() if key not in _EXECUTION_OPTIONS and value is not None}
        contract["engine"] = self.engine
        if string(contract, "optimizer", "adam") == "adam":
            contract.pop("optimizer", None)
        else:
            contract["adamWWeightDecay"] = real(contract, "adamWWeightDecay", 0.01)
        contract["trainingSeed"] = str(integer(contract, "trainingSeed", minimum=0))
        return content_id("grpo-experiment-v1", {
            "model": model.to_json(), "training": contract, "score_target": "remaining-progress-v1",
        })

    def optimizer_configuration(self) -> JSONObject:
        name = string(self.fields, "optimizer", "adam")
        rate = real(self.fields, "learningRate")
        result: JSONObject = {
            "kind": name, "learningRate": rate,
            "beta1": 0.9, "beta2": 0.999, "epsilon": 1e-8, "biasCorrection": False,
        }
        if name == "muon":
            result.update({
                "learningRate": real(self.fields, "muonLearningRate"), "adamWLearningRate": rate,
                "weightDecay": real(self.fields, "adamWWeightDecay", 0.01), "muonWeightDecay": 0,
                "momentum": 0.95, "nesterov": True, "nsSteps": 5,
            })
        return result
