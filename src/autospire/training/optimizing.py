"""PyTorch optimizer construction (Moonlight Muon + companion AdamW) for RLOO training and checkpoint restore."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping
from math import cos, isfinite, pi, sqrt
from typing import Any

import torch
from torch import nn
from torch.optim import Optimizer

from autospire.config import OptimizerConfig
from autospire.json_types import JSONObject
from autospire.training.checkpoint import valid_checkpoint_values

_FLOAT32_MAX = torch.finfo(torch.float32).max
_ACTIVE_EXPERTS = "optimizer.active_experts"
LEARNING_RATE_SCHEDULE_FIELDS = (
    ("learningRateSchedule", "learning_rate_schedule"), ("warmupUpdates", "warmup_updates"),
    ("decayUpdates", "decay_updates"), ("minLearningRateRatio", "min_learning_rate_ratio"),
)
type _Schedule = Callable[[int], float]
type _SlotGroup = tuple[Optimizer, nn.Parameter, dict[str, torch.Tensor]]


class OptimizerConfigError(ValueError):
    """The training or checkpoint settings cannot configure the optimizer."""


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


def _schedule_ratio(config: OptimizerConfig) -> _Schedule | None:
    name = config.learning_rate_schedule
    warmup = config.warmup_updates
    if name == "constant":
        if not warmup:
            return None
        return lambda step: min(step + 1, warmup) / warmup
    assert config.decay_updates is not None
    assert config.min_learning_rate_ratio is not None
    decay = config.decay_updates
    floor = config.min_learning_rate_ratio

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


def _read_adamw_step(tensors: Mapping[str, torch.Tensor], key: str) -> int:
    counter = tensors.get(key)
    if counter is None or counter.ndim != 0 or counter.dtype != torch.float32:
        raise OptimizerConfigError(f"Expected {key} to be a scalar float32 tensor")
    value = float(counter.item())
    if not isfinite(value) or not value.is_integer():
        raise OptimizerConfigError(f"Expected {key} to be an integer-valued scalar float32 tensor")
    return int(value)


def _optimizer_step(tensors: Mapping[str, torch.Tensor], expected_updates: int | None) -> int:
    step = _read_step(tensors, "optimizer.step")
    if step < 0:
        raise OptimizerConfigError("Expected a nonnegative optimizer.step")
    if expected_updates is not None and step != expected_updates:
        raise OptimizerConfigError(f"Checkpoint optimizer.step={step} differs from manifest updates={expected_updates}")
    return step


def _muon_adjust_lr(lr: float, adjust_lr_fn: str | None, shape: torch.Size) -> float:
    a, b = shape[:2]
    if adjust_lr_fn is None or adjust_lr_fn == "original":
        return lr * sqrt(max(1.0, a / b))
    if adjust_lr_fn == "match_rms_adamw":
        return lr * 0.2 * sqrt(max(a, b))
    if adjust_lr_fn == "spectral_unclamped":
        return lr * sqrt(a / b)
    return lr


@torch.no_grad()
def _batched_muon_step(muon_opt: torch.optim.Muon) -> None:
    """Shape-grouped batched Newton-Schulz Muon step, state-identical to torch.optim.Muon."""
    for group in muon_opt.param_groups:
        lr = float(group["lr"])
        weight_decay = float(group["weight_decay"])
        momentum = float(group["momentum"])
        nesterov = bool(group["nesterov"])
        a, b, c = group["ns_coefficients"]
        eps = float(group["eps"])
        ns_steps = int(group["ns_steps"])
        adjust_lr_fn = group["adjust_lr_fn"]

        buckets: dict[tuple[torch.Size, torch.dtype], tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]] = defaultdict(lambda: ([], [], []))
        for p in group["params"]:
            grad = p.grad
            if grad is None:
                continue
            state = muon_opt.state[p]
            buf = state.get("momentum_buffer")
            if buf is None:
                buf = torch.zeros_like(grad, memory_format=torch.preserve_format)
                state["momentum_buffer"] = buf
            ps, gs, bs = buckets[(p.shape, p.dtype)]
            ps.append(p)
            gs.append(grad)
            bs.append(buf)

        for (shape, dtype), (ps, gs, bs) in buckets.items():
            torch._foreach_lerp_(bs, gs, 1.0 - momentum)
            u_list = torch._foreach_lerp(gs, bs, momentum) if nesterov else bs
            x = torch.stack(u_list).to(dtype=torch.bfloat16)
            transposed = shape[0] > shape[1]
            if transposed:
                x = x.transpose(-2, -1).contiguous()
            norms = x.flatten(1).norm(dim=1).clamp_(min=eps).view(-1, 1, 1)
            x.div_(norms)
            for _ in range(ns_steps):
                gram = torch.bmm(x, x.transpose(-2, -1))
                gram_update = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
                x = torch.baddbmm(x, gram_update, x, beta=a)
            if transposed:
                x = x.transpose(-2, -1)
            if weight_decay != 0.0:
                torch._foreach_mul_(ps, 1.0 - lr * weight_decay)
            adj_lr = _muon_adjust_lr(lr, adjust_lr_fn, shape)
            updates = list(x.to(dtype=dtype).unbind(0))
            torch._foreach_add_(ps, updates, alpha=-adj_lr)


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
            torch.optim.Muon(
                muon_groups, lr=self._last_lr, weight_decay=weight_decay, momentum=momentum,
                nesterov=nesterov, ns_steps=ns_steps, adjust_lr_fn="match_rms_adamw",
            )
            if muon_groups else None
        )
        self._fused_adamw = bool(adamw_groups) and all(
            p.is_cuda and p.is_floating_point() for g in adamw_groups for p in g["params"]
        )
        self.adamw = (
            torch.optim.AdamW(
                adamw_groups, lr=self._last_lr, betas=betas, eps=eps, weight_decay=weight_decay,
                fused=self._fused_adamw,
            )
            if adamw_groups else None
        )
        self._batched_muon = self.muon is not None and all(
            p.is_cuda and p.is_floating_point() for g in muon_groups for p in g["params"]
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
            if self._batched_muon:
                _batched_muon_step(self.muon)
            else:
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
                if f"muon.{name}.momentum_buffer" in tensors or f"adamw.{name}.exp_avg_sq" in tensors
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
            slots = ("momentum_buffer",) if muon else ("exp_avg", "exp_avg_sq", "step")
            character = self._expert_by_name.get(name)
            # RLOO fills missing ordinary gradients with zeros. Only absent experts
            # and annealed-off successor parameters may skip a step.
            is_successor = name.startswith("successor_head.") or name == "removed"
            if not step or (training_checkpoint and character is not None and character not in active):
                continue
            if (not training_checkpoint or is_successor) and not any(f"{prefix}.{slot}" in remaining for slot in slots):
                continue
            if not muon:
                local = _read_adamw_step(remaining, f"{prefix}.step")
                if not 1 <= local <= step:
                    raise OptimizerConfigError(f"Checkpoint {prefix}.step={local} must be in [1, {step}]")
                if training_checkpoint and not is_successor and local != counts.setdefault(character, local):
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
                second_moment = not muon and slot == "exp_avg_sq"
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
                device = param.device if (slot != "step" or self._fused_adamw) else torch.device("cpu")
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


def make_optimizer(model: nn.Module, config: OptimizerConfig | JSONObject) -> MoonlightOptimizer:
    """Build the Moonlight Muon + companion AdamW optimizer from training settings."""
    if isinstance(config, OptimizerConfig):
        cfg = config
    else:
        try:
            cfg = OptimizerConfig.from_json(config)
        except ValueError as error:
            raise OptimizerConfigError(str(error)) from error
    ratio = _schedule_ratio(cfg)
    names = muon_parameter_names(model)
    return MoonlightOptimizer(
        model,
        muon_names=names,
        base_lr=cfg.learning_rate,
        ratio=ratio,
        momentum=cfg.momentum,
        weight_decay=cfg.weight_decay,
        nesterov=cfg.nesterov,
        ns_steps=cfg.ns_steps,
        betas=(cfg.beta1, cfg.beta2),
        eps=cfg.epsilon,
        critic_lr_multiplier=cfg.critic_learning_rate_multiplier,
    )


def optimizer_learning_rates(optimizer: MoonlightOptimizer | Optimizer) -> JSONObject:
    """Read the effective rates stored with the latest optimizer update."""
    if isinstance(optimizer, MoonlightOptimizer):
        rates: JSONObject = {"learning_rate": optimizer.learning_rate, "adamw_learning_rate": optimizer.learning_rate}
        if optimizer.critic_learning_rate != optimizer.learning_rate:
            rates["critic_learning_rate"] = optimizer.critic_learning_rate
        return rates
    return {"learning_rate": float(optimizer.param_groups[0]["lr"])}
