"""MLX optimizer construction for RLOO training and checkpoint restore."""

from collections.abc import Callable

from mlx import core as mx
from mlx import nn
from mlx.optimizers import Adam, AdamW, MultiOptimizer, Muon, Optimizer, cosine_decay

from autospire.config import MIN_ADAM_EPSILON, flag, integer, real, string
from autospire.json_types import JSONObject

_FLOAT32_MAX = float.fromhex("0x1.fffffep127")
_HIDDEN_LINEAR_PREFIXES = (
    "backbone.layers.blocks.", "action_decoder.layers.blocks.",
    "history.pooling_attention.", "history.mingru.layers.", "scene.blocks.",
    "policy_head_hidden.", "successor_head_hidden.",
)
_HIDDEN_LINEAR_PATHS = ("history.pool_in", "history.pool_out")
_MUON_CONFIG_FIELDS = ("adamWLearningRate", "weightDecay", "muonWeightDecay", "momentum", "nesterov", "nsSteps")
LEARNING_RATE_SCHEDULE_FIELDS = (
    ("learningRateSchedule", "learning_rate_schedule"), ("warmupUpdates", "warmup_updates"),
    ("decayUpdates", "decay_updates"), ("minLearningRateRatio", "min_learning_rate_ratio"),
)
_SHARED_CONFIG_FIELDS = ("beta1", "beta2", "epsilon", "biasCorrection", *(key for key, _ in LEARNING_RATE_SCHEDULE_FIELDS))
type _Schedule = Callable[[mx.array], mx.array]


class OptimizerConfigError(ValueError):
    """The training or checkpoint settings cannot configure the optimizer."""


def muon_parameter_names(model: nn.Module) -> frozenset[str]:
    """Hidden projections and recurrent matrices use Muon; the remaining leaves use AdamW."""
    names: set[str] = set()
    for path, module in model.named_modules():
        if isinstance(module, nn.Linear) and module.weight.ndim == 2 and (
            path.startswith(_HIDDEN_LINEAR_PREFIXES) or path in _HIDDEN_LINEAR_PATHS
        ):
            names.add(f"{path}.weight")
    return frozenset(names)


def _schedule_ratio(config: JSONObject) -> _Schedule | None:
    name = string(config, "learningRateSchedule", "constant")
    warmup = integer(config, "warmupUpdates", 0, minimum=0)
    if name == "constant":
        if "decayUpdates" in config or "minLearningRateRatio" in config:
            raise OptimizerConfigError("Decay settings require a linear or cosine learning rate schedule")
        if not warmup:
            return None
        return lambda step: mx.minimum(step + 1, warmup) / warmup
    if name not in ("linear", "cosine"):
        raise OptimizerConfigError(f"Unknown learning rate schedule {name!r}")
    decay = integer(config, "decayUpdates")
    floor = real(config, "minLearningRateRatio", 0)
    if floor > 1:
        raise OptimizerConfigError("Expected minLearningRateRatio in [0, 1]")

    def linear_ratio(elapsed: mx.array) -> mx.array:
        remaining = decay - mx.minimum(elapsed, decay)
        return floor + (1 - floor) * (remaining / decay)

    decay_ratio = cosine_decay(1, decay, end=floor) if name == "cosine" else linear_ratio

    def ratio(step: mx.array) -> mx.array:
        # MLX passes the number of completed updates before applying gradients.
        if not warmup:
            return decay_ratio(step)
        elapsed = mx.maximum(step, warmup) - warmup
        return mx.where(step < warmup, (step + 1) / warmup, decay_ratio(elapsed))

    return ratio


def _scheduled_rate(base: float, ratio: _Schedule | None) -> float | _Schedule:
    return base if ratio is None else lambda step: base * ratio(step)


def make_optimizer(model: nn.Module, config: JSONObject) -> Optimizer:
    """Build an MLX optimizer from the canonical training/checkpoint settings."""
    name = string(config, "kind")
    learning_rate = real(config, "learningRate")
    beta1, beta2 = real(config, "beta1", 0.9), real(config, "beta2", 0.999)
    epsilon = real(config, "epsilon", 1e-8)
    bias_correction = flag(config, "biasCorrection")
    if (not 0 < learning_rate <= _FLOAT32_MAX or not MIN_ADAM_EPSILON <= epsilon <= _FLOAT32_MAX
            or beta1 >= 1 or beta2 >= 1):
        raise OptimizerConfigError("Expected positive FP32 learning rate, normal FP32 epsilon, and betas in [0, 1)")
    betas = [beta1, beta2]
    ratio = _schedule_ratio(config)
    rate = _scheduled_rate(learning_rate, ratio)
    if name == "adam":
        if any(key in config for key in _MUON_CONFIG_FIELDS):
            raise OptimizerConfigError("Adam does not take Muon or AdamW options")
        return Adam(rate, betas=betas, eps=epsilon, bias_correction=bias_correction)
    if name != "muon":
        raise OptimizerConfigError(f"Unknown RLOO optimizer {name!r}")
    adam_rate = real(config, "adamWLearningRate")
    adam_decay = real(config, "weightDecay", 0.01)
    muon_decay = real(config, "muonWeightDecay", 0)
    momentum = real(config, "momentum", 0.95)
    if not 0 < adam_rate <= _FLOAT32_MAX or max(adam_decay, muon_decay) > _FLOAT32_MAX or momentum >= 1:
        raise OptimizerConfigError("Invalid RLOO Muon or companion AdamW settings")
    names = muon_parameter_names(model)
    return MultiOptimizer(
        [
            Muon(rate, momentum=momentum, weight_decay=muon_decay,
                 nesterov=flag(config, "nesterov", True), ns_steps=integer(config, "nsSteps", 5)),
            AdamW(_scheduled_rate(adam_rate, ratio), betas=betas, eps=epsilon, weight_decay=adam_decay,
                  bias_correction=bias_correction),
        ],
        [lambda path, _gradient: path in names],
    )


def adam_comparison_configuration(config: JSONObject) -> JSONObject:
    """Use the companion's rate and settings shared with the Adam baseline."""
    return {"kind": "adam", "learningRate": config["adamWLearningRate"],
            **{key: config[key] for key in _SHARED_CONFIG_FIELDS if key in config}}


def optimizer_learning_rates(optimizer: Optimizer) -> JSONObject:
    """Read the effective rates stored by MLX with its latest update."""
    rates: JSONObject = {"learning_rate": optimizer.learning_rate.item()}
    if isinstance(optimizer, MultiOptimizer):
        rates["adamw_learning_rate"] = optimizer.optimizers[1].learning_rate.item()
    return rates
