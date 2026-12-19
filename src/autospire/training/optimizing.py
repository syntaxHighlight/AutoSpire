"""PyTorch optimizer construction (Moonlight Muon + companion AdamW) for RLOO training and checkpoint restore."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from math import cos, pi, sqrt
from typing import Any

import torch
from torch import nn
from torch.optim import Optimizer

from autospire.config import (
    MIN_ADAM_EPSILON,
    MOONLIGHT_MUON_KIND,
    flag,
    integer,
    real,
    string,
)
from autospire.json_types import JSONObject
from autospire.training.checkpoint import valid_checkpoint_values

_FLOAT32_MAX = float.fromhex("0x1.fffffep127")
_NS_COEFFS = (3.4445, -4.7750, 2.0315)
_ACTIVE_EXPERTS = "optimizer.active_experts"
LEARNING_RATE_SCHEDULE_FIELDS = (
    ("learningRateSchedule", "learning_rate_schedule"), ("warmupUpdates", "warmup_updates"),
    ("decayUpdates", "decay_updates"), ("minLearningRateRatio", "min_learning_rate_ratio"),
)
type _Schedule = Callable[[int], float]
type _SlotGroup = tuple[Optimizer, nn.Parameter, dict[str, torch.Tensor]]


class OptimizerConfigError(ValueError):
    """The training or checkpoint settings cannot configure the optimizer."""


def _zeropower_via_newtonschulz5(direction: torch.Tensor, *, steps: int, eps: float = 1e-7) -> torch.Tensor:
    a, b, c = _NS_COEFFS
    transpose = direction.size(-2) > direction.size(-1)
    ortho = direction.mT if transpose else direction
    peak = ortho.abs().amax(dim=(-2, -1), keepdim=True)
    # Scale each matrix independently so an outlier cannot change its peers' eps behavior.
    scale = torch.where(peak > 1e15, peak, 1.0)
    norm = torch.linalg.vector_norm(ortho / scale, dim=(-2, -1), keepdim=True) * scale
    ortho = ortho / (norm + eps)
    # Keep normalization and momentum in FP32. Only the aligned batched
    # products use BF16 Tensor Cores on the CUDA training backend.
    if ortho.is_cuda and ortho.size(-1) % 8 == 0 and ortho.size(-2) % 8 == 0:
        ortho = ortho.bfloat16()
    for _ in range(steps):
        gram = torch.bmm(ortho, ortho.mT)
        polynomial = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
        ortho = torch.baddbmm(ortho, polynomial, ortho, beta=a)
    return ortho.mT if transpose else ortho


class MoonlightMuon(Optimizer):
    """Muon with Moonlight's 0.2 * sqrt(max(A, B)) shape scaling and decoupled weight decay."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter] | Iterable[dict[str, Any]],
        lr: float = 1e-3,
        *,
        momentum: float = 0.95,
        weight_decay: float = 0.01,
        nesterov: bool = True,
        ns_steps: int = 5,
        eps: float = 1e-7,
        qkv_params: Iterable[nn.Parameter] = (),
    ) -> None:
        defaults: dict[str, Any] = {
            "lr": float(lr),
            "momentum": float(momentum),
            "weight_decay": float(weight_decay),
            "nesterov": bool(nesterov),
            "ns_steps": int(ns_steps),
            "eps": float(eps),
        }
        super().__init__(params, defaults)
        self._qkv = frozenset(qkv_params)

    @property
    def learning_rate(self) -> float:
        return float(self.param_groups[0]["lr"])

    @property
    def momentum(self) -> float:
        return float(self.param_groups[0]["momentum"])

    @property
    def weight_decay(self) -> float:
        return float(self.param_groups[0]["weight_decay"])

    @property
    def nesterov(self) -> bool:
        return bool(self.param_groups[0]["nesterov"])

    @property
    def ns_steps(self) -> int:
        return int(self.param_groups[0]["ns_steps"])

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = float(group["lr"])
            beta = float(group["momentum"])
            decay = float(group["weight_decay"])
            nesterov = bool(group["nesterov"])
            ns_steps = int(group["ns_steps"])
            eps = float(group["eps"])
            batches: dict[tuple[torch.device, torch.dtype, torch.Size, bool], list[torch.Tensor]] = {}
            for param in group["params"]:
                if param.grad is None:
                    continue
                if param.ndim != 2:
                    raise ValueError(f"MoonlightMuon expects 2D parameter, got shape {tuple(param.shape)}")
                batches.setdefault((param.device, param.dtype, param.shape, param in self._qkv), []).append(param)
            for (_, dtype, shape, qkv), params in batches.items():
                grads = [p.grad.float() for p in params if p.grad is not None]
                buffers: list[torch.Tensor] = []
                for param in params:
                    state = self.state[param]
                    if "v" not in state:
                        state["v"] = torch.zeros_like(param, dtype=torch.float32)
                    buffers.append(state["v"])
                torch._foreach_mul_(buffers, beta)
                torch._foreach_add_(buffers, grads)
                direction = torch.stack(buffers)
                if nesterov:
                    direction = torch.stack(grads).add_(direction, alpha=beta)
                # Momentum and checkpoint slots follow physical parameters. Only
                # NS normalization, iterations and Moonlight scaling see logical matrices.
                matrices = direction.view(-1, shape[1], shape[1]) if qkv else direction
                orthogonal = _zeropower_via_newtonschulz5(matrices, steps=ns_steps, eps=eps).reshape_as(direction)
                scale = 0.2 * sqrt(max(matrices.shape[-2:]))
                torch._foreach_mul_(params, 1.0 - lr * decay)
                torch._foreach_add_(params, orthogonal.to(dtype).contiguous().unbind(), alpha=-(lr * scale))
        return loss


class CompanionAdamW(Optimizer):
    """Decoupled AdamW supporting both bias_correction=True and bias_correction=False."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter] | Iterable[dict[str, Any]],
        lr: float = 1e-3,
        *,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        bias_correction: bool = True,
    ) -> None:
        defaults: dict[str, Any] = {
            "lr": float(lr),
            "betas": (float(betas[0]), float(betas[1])),
            "eps": float(eps),
            "weight_decay": float(weight_decay),
            "bias_correction": bool(bias_correction),
        }
        super().__init__(params, defaults)

    @property
    def learning_rate(self) -> float:
        return float(self.param_groups[0]["lr"])

    @property
    def betas(self) -> tuple[float, float]:
        b1, b2 = self.param_groups[0]["betas"]
        return float(b1), float(b2)

    @property
    def eps(self) -> float:
        return float(self.param_groups[0]["eps"])

    @property
    def weight_decay(self) -> float:
        return float(self.param_groups[0]["weight_decay"])

    @property
    def bias_correction(self) -> bool:
        return bool(self.param_groups[0]["bias_correction"])

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = float(group["lr"])
            beta1, beta2 = group["betas"]
            eps = float(group["eps"])
            decay = float(group["weight_decay"])
            bias_correction = bool(group["bias_correction"])
            # Experts can have different CPU step counters after missing an update.
            batches: dict[tuple[torch.device, torch.dtype, int], list[torch.Tensor]] = {}
            for param in group["params"]:
                if param.grad is None:
                    continue
                state = self.state[param]
                if "m" not in state:
                    state["step"] = torch.zeros((), dtype=torch.int64)
                    state["m"] = torch.zeros_like(param, dtype=torch.float32)
                    state["v"] = torch.zeros_like(param, dtype=torch.float32)
                state["step"].add_(1)
                step = int(state["step"].item()) if bias_correction else 0
                batches.setdefault((param.device, param.dtype, step), []).append(param)
            for (_, dtype, step), params in batches.items():
                grads = [p.grad.float() for p in params if p.grad is not None]
                m = [self.state[p]["m"] for p in params]
                v = [self.state[p]["v"] for p in params]
                torch._foreach_mul_(m, beta1)
                torch._foreach_add_(m, grads, alpha=1.0 - beta1)
                torch._foreach_mul_(v, beta2)
                torch._foreach_addcmul_(v, grads, grads, value=1.0 - beta2)
                if bias_correction:
                    step_size = lr / (1.0 - beta1**step)
                    denom = torch._foreach_div(v, 1.0 - beta2**step)
                    torch._foreach_sqrt_(denom)
                else:
                    step_size = lr
                    denom = torch._foreach_sqrt(v)
                torch._foreach_add_(denom, eps)
                torch._foreach_mul_(params, 1.0 - lr * decay)
                if dtype == torch.float32:
                    torch._foreach_addcdiv_(params, m, denom, value=-step_size)
                else:
                    updates = tuple(u.to(dtype) for u in torch._foreach_div(m, denom))
                    torch._foreach_add_(params, updates, alpha=-step_size)
        return loss


_ADAMW_ONLY_LINEAR_WEIGHTS = frozenset({"critic.readout.weight"})


def muon_parameter_names(model: nn.Module) -> frozenset[str]:
    """Select hidden linear weights with two non-singleton dimensions, keeping output classifier heads on AdamW."""
    return frozenset(
        name
        for path, module in model.named_modules()
        if isinstance(module, nn.Linear)
        and module.weight.ndim == 2
        and min(module.weight.shape) > 1
        and (name := f"{path}.weight" if path else "weight") not in _ADAMW_ONLY_LINEAR_WEIGHTS
    )


def _schedule_ratio(config: JSONObject) -> _Schedule | None:
    if "learningRateSchedule" in config or "warmupUpdates" in config:
        name = string(config, "learningRateSchedule")
        warmup = integer(config, "warmupUpdates", minimum=0)
    else:
        name, warmup = "constant", 0
    if name == "constant":
        if "decayUpdates" in config or "minLearningRateRatio" in config:
            raise OptimizerConfigError("Decay settings require a linear or cosine learning rate schedule")
        if not warmup:
            return None
        return lambda step: min(step + 1, warmup) / warmup
    if name not in ("linear", "cosine"):
        raise OptimizerConfigError(f"Unknown learning rate schedule {name!r}")
    decay = integer(config, "decayUpdates")
    floor = real(config, "minLearningRateRatio")
    if floor > 1:
        raise OptimizerConfigError("Expected minLearningRateRatio in [0, 1]")

    def decay_ratio(elapsed: int) -> float:
        clamped = min(elapsed, decay)
        if name == "linear":
            return floor + (1.0 - floor) * ((decay - clamped) / decay)
        return floor + 0.5 * (1.0 - floor) * (1.0 + cos(pi * clamped / decay))

    def ratio(step: int) -> float:
        if not warmup:
            return decay_ratio(step)
        if step < warmup:
            return (step + 1) / warmup
        return decay_ratio(step - warmup)

    return ratio


def _optimizer_param_groups(
    base_params: list[nn.Parameter], critic_params: list[nn.Parameter], critic_lr_multiplier: float,
) -> list[dict[str, Any]]:
    if critic_lr_multiplier == 1.0 or not critic_params:
        combined = [*base_params, *critic_params]
        return [{"params": combined, "lr_scale": 1.0}] if combined else []
    groups: list[dict[str, Any]] = []
    if base_params:
        groups.append({"params": base_params, "lr_scale": 1.0})
    groups.append({"params": critic_params, "lr_scale": critic_lr_multiplier})
    return groups


def _read_step(tensors: Mapping[str, torch.Tensor], key: str) -> int:
    counter = tensors.get(key)
    if counter is None or counter.ndim != 0 or counter.dtype != torch.int64:
        raise OptimizerConfigError(f"Expected {key} to be a scalar int64 tensor")
    return int(counter.item())


def _optimizer_step(tensors: Mapping[str, torch.Tensor], expected_updates: int | None) -> int:
    step = _read_step(tensors, "optimizer.step")
    if step < 0:
        raise OptimizerConfigError("Expected a nonnegative optimizer.step")
    if expected_updates is not None and step != expected_updates:
        raise OptimizerConfigError(f"Checkpoint optimizer.step={step} differs from manifest updates={expected_updates}")
    return step


class MoonlightOptimizer:
    """Composite scheduled Moonlight Muon + companion AdamW optimizer with name-keyed state persistence."""

    def __init__(
        self,
        model: nn.Module,
        *,
        muon_names: frozenset[str],
        base_lr: float,
        ratio: _Schedule | None,
        momentum: float,
        weight_decay: float,
        nesterov: bool,
        ns_steps: int,
        betas: tuple[float, float],
        eps: float,
        bias_correction: bool,
        critic_lr_multiplier: float = 1.0,
    ) -> None:
        self._base_lr = float(base_lr)
        self._critic_lr_multiplier = float(critic_lr_multiplier)
        self._ratio = ratio
        self.step_count = 0
        self._last_lr = self._scheduled_lr(0)

        base_muon_params: list[nn.Parameter] = []
        critic_muon_params: list[nn.Parameter] = []
        base_adamw_params: list[nn.Parameter] = []
        critic_adamw_params: list[nn.Parameter] = []
        self._param_to_name: dict[int, str] = {}
        self._name_to_param: dict[str, nn.Parameter] = {}
        self._muon_names = muon_names
        self._expert_by_name: dict[str, str] = {}
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            self._param_to_name[id(param)] = name
            self._name_to_param[name] = param
            if ".character_experts." in name:
                self._expert_by_name[name] = name.partition(".character_experts.")[2].partition(".")[0]
            is_critic = name == "critic" or name.startswith("critic.")
            if name in muon_names:
                (critic_muon_params if is_critic else base_muon_params).append(param)
            else:
                (critic_adamw_params if is_critic else base_adamw_params).append(param)
        self._expert_characters = tuple(sorted(set(self._expert_by_name.values())))

        muon_groups = _optimizer_param_groups(base_muon_params, critic_muon_params, self._critic_lr_multiplier)
        adamw_groups = _optimizer_param_groups(base_adamw_params, critic_adamw_params, self._critic_lr_multiplier)
        self.muon = (
            MoonlightMuon(
                muon_groups, lr=self._last_lr, momentum=momentum, weight_decay=weight_decay,
                nesterov=nesterov, ns_steps=ns_steps,
                qkv_params=(p for name, p in self._name_to_param.items()
                            if name == "qkv_proj.weight" or name.endswith(".qkv_proj.weight")),
            )
            if muon_groups else None
        )
        self.adamw = (
            CompanionAdamW(
                adamw_groups, lr=self._last_lr, betas=betas, eps=eps, weight_decay=weight_decay,
                bias_correction=bias_correction,
            )
            if adamw_groups else None
        )
        self._apply_lr(self._last_lr)

    def _scheduled_lr(self, completed_updates: int) -> float:
        return self._base_lr if self._ratio is None else self._base_lr * self._ratio(completed_updates)

    def _apply_lr(self, lr: float) -> None:
        self._last_lr = lr
        for sub in (self.muon, self.adamw):
            if sub is not None:
                for group in sub.param_groups:
                    group["lr"] = lr * float(group.get("lr_scale", 1.0))

    @property
    def learning_rate(self) -> float:
        return self._last_lr

    @property
    def critic_learning_rate(self) -> float:
        return self._last_lr * self._critic_lr_multiplier

    def zero_grad(self, *, set_to_none: bool = True) -> None:
        for sub in (self.muon, self.adamw):
            if sub is not None:
                sub.zero_grad(set_to_none=set_to_none)

    def step(self) -> None:
        lr = self._scheduled_lr(self.step_count)
        self._apply_lr(lr)
        if self.muon is not None:
            self.muon.step()
        if self.adamw is not None:
            self.adamw.step()
        self.step_count += 1

    def state_tensors(self, *, training_checkpoint: bool = False) -> dict[str, torch.Tensor]:
        tensors = {name: value.clone() for name, value in self.state_views().items()}
        if training_checkpoint and self._expert_characters:
            # A separate presence bit survives loss of every slot for an active character.
            active = {
                character for name, character in self._expert_by_name.items()
                if f"muon.{name}.v" in tensors or f"adamw.{name}.v" in tensors
            }
            tensors[_ACTIVE_EXPERTS] = torch.tensor([name in active for name in self._expert_characters], dtype=torch.bool)
        return tensors

    def state_views(self) -> dict[str, torch.Tensor]:
        """Borrow live slots for a batched transaction snapshot."""
        tensors: dict[str, torch.Tensor] = {
            "optimizer.step": torch.tensor(self.step_count, dtype=torch.int64),
        }
        if self.muon is not None:
            for param, state in self.muon.state.items():
                name = self._param_to_name[id(param)]
                for key, value in state.items():
                    if isinstance(value, torch.Tensor):
                        tensors[f"muon.{name}.{key}"] = value.detach()
        if self.adamw is not None:
            for param, state in self.adamw.state.items():
                name = self._param_to_name[id(param)]
                for key, value in state.items():
                    if isinstance(value, torch.Tensor):
                        tensors[f"adamw.{name}.{key}"] = value.detach()
        return tensors

    def _validate_slots(
        self, tensors: Mapping[str, torch.Tensor], step: int, *, training_checkpoint: bool, check_values: bool,
    ) -> list[_SlotGroup]:
        remaining = dict(tensors)
        del remaining["optimizer.step"]
        active: set[str] = set()
        if training_checkpoint and self._expert_characters:
            characters = self._expert_characters
            mask = remaining.pop(_ACTIVE_EXPERTS, None)
            if mask is None or mask.dtype != torch.bool or mask.shape != (len(characters),):
                raise OptimizerConfigError(f"Expected {_ACTIVE_EXPERTS} to be a boolean vector for {characters}")
            active = {name for name, used in zip(characters, mask.tolist(), strict=True) if used}
            if not step and active:
                raise OptimizerConfigError(f"Unexpected {_ACTIVE_EXPERTS} at optimizer.step=0")

        groups: list[_SlotGroup] = []
        counts: dict[str | None, int] = {None: step}
        for name, param in self._name_to_param.items():
            muon = name in self._muon_names
            prefix = f"{'muon' if muon else 'adamw'}.{name}"
            slots = ("v",) if muon else ("m", "v", "step")
            character = self._expert_by_name.get(name)
            # RLOO fills missing ordinary gradients with zeros. Only absent experts
            # may skip a step. Generic optimizers and debug snapshots can be sparse.
            if not step or (training_checkpoint and character is not None and character not in active):
                continue
            if not training_checkpoint and not any(f"{prefix}.{slot}" in remaining for slot in slots):
                continue
            if not muon:
                local = _read_step(remaining, f"{prefix}.step")
                if not 1 <= local <= step:
                    raise OptimizerConfigError(f"Checkpoint {prefix}.step={local} must be in [1, {step}]")
                if training_checkpoint and local != counts.setdefault(character, local):
                    raise OptimizerConfigError(f"Checkpoint {prefix}.step={local}, expected {counts[character]}")
            values: dict[str, torch.Tensor] = {}
            for slot in slots:
                key = f"{prefix}.{slot}"
                value = remaining.pop(key, None)
                if value is None:
                    raise OptimizerConfigError(f"Missing optimizer slot {key}")
                if slot != "step" and (value.shape != param.shape or value.dtype != torch.float32):
                    raise OptimizerConfigError(
                        f"Checkpoint {key} has {value.dtype} {tuple(value.shape)}, expected float32 {tuple(param.shape)}"
                    )
                second_moment = not muon and slot == "v"
                if check_values and not valid_checkpoint_values(value, nonnegative=second_moment):
                    required = "finite and nonnegative" if second_moment else "finite"
                    raise OptimizerConfigError(f"Expected {key} to be {required}")
                values[slot] = value
            sub = self.muon if muon else self.adamw
            assert sub is not None
            groups.append((sub, param, values))
        if remaining:
            raise OptimizerConfigError(f"Unexpected optimizer slot {min(remaining)}")
        return groups

    def load_state_tensors(
        self, tensors: Mapping[str, torch.Tensor], *, expected_updates: int | None = None, rollback_lr: float | None = None,
        training_checkpoint: bool = False,
    ) -> None:
        step = _optimizer_step(tensors, expected_updates)
        groups = self._validate_slots(
            tensors, step, training_checkpoint=training_checkpoint, check_values=rollback_lr is None,
        )
        for _, param, slots in groups:
            for slot, value in slots.items():
                device = torch.device("cpu") if slot == "step" else param.device
                slots[slot] = value.detach().to(device=device, copy=True)
        if self.muon is not None:
            self.muon.state.clear()
        if self.adamw is not None:
            self.adamw.state.clear()
        self.step_count = step
        for sub, param, slots in groups:
            sub.state[param] = slots
        self._apply_lr(self._scheduled_lr(self.step_count) if rollback_lr is None else rollback_lr)

    def all_state_tensors(self) -> list[torch.Tensor]:
        out: list[torch.Tensor] = []
        for sub in (self.muon, self.adamw):
            if sub is not None:
                for state in sub.state.values():
                    for value in state.values():
                        if isinstance(value, torch.Tensor):
                            out.append(value)
        return out


def make_optimizer(model: nn.Module, config: JSONObject) -> MoonlightOptimizer:
    """Build the Moonlight Muon + companion AdamW optimizer from training settings."""
    name = string(config, "kind")
    if name != MOONLIGHT_MUON_KIND:
        raise OptimizerConfigError(f"Unsupported RLOO optimizer {name!r}; expected {MOONLIGHT_MUON_KIND!r}")
    learning_rate = real(config, "learningRate")
    beta1, beta2 = real(config, "beta1"), real(config, "beta2")
    epsilon = real(config, "epsilon")
    bias_correction = flag(config, "biasCorrection", default=None)
    if (
        not 0 < learning_rate <= _FLOAT32_MAX
        or not MIN_ADAM_EPSILON <= epsilon <= _FLOAT32_MAX
        or beta1 >= 1 or beta2 >= 1
    ):
        raise OptimizerConfigError("Expected positive FP32 learning rate, normal FP32 epsilon, and betas in [0, 1)")
    ratio = _schedule_ratio(config)
    weight_decay = real(config, "weightDecay")
    momentum = real(config, "momentum")
    critic_lr_multiplier = real(config, "criticLearningRateMultiplier", 1.0)
    if (
        not 0 < critic_lr_multiplier <= _FLOAT32_MAX
        or learning_rate * critic_lr_multiplier > _FLOAT32_MAX
    ):
        raise OptimizerConfigError("Expected positive FP32 criticLearningRateMultiplier")
    if weight_decay > _FLOAT32_MAX or momentum >= 1:
        raise OptimizerConfigError("Invalid RLOO Moonlight Muon or companion AdamW settings")
    names = muon_parameter_names(model)
    return MoonlightOptimizer(
        model,
        muon_names=names,
        base_lr=learning_rate,
        ratio=ratio,
        momentum=momentum,
        weight_decay=weight_decay,
        nesterov=flag(config, "nesterov", default=None),
        ns_steps=integer(config, "nsSteps"),
        betas=(beta1, beta2),
        eps=epsilon,
        bias_correction=bias_correction,
        critic_lr_multiplier=critic_lr_multiplier,
    )


def optimizer_learning_rates(optimizer: MoonlightOptimizer | Optimizer) -> JSONObject:
    """Read the effective rates stored with the latest optimizer update."""
    if isinstance(optimizer, MoonlightOptimizer):
        rates: JSONObject = {"learning_rate": optimizer.learning_rate, "adamw_learning_rate": optimizer.learning_rate}
        if optimizer.critic_learning_rate != optimizer.learning_rate:
            rates["critic_learning_rate"] = optimizer.critic_learning_rate
        return rates
    return {"learning_rate": float(optimizer.param_groups[0]["lr"])}
