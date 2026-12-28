"""PyTorch optimizer construction (Moonlight Muon + 3D StaticMoE Muon + companion AdamW) for RLOO training."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping
from math import cos, isfinite, pi, sqrt
from typing import Any

import torch
from torch import nn
from torch.optim import Optimizer

from autospire.config import (
    DEFAULT_ADAM_BETAS,
    DEFAULT_ADAM_EPSILON,
    DEFAULT_MUON_MOMENTUM,
    DEFAULT_MUON_NESTEROV,
    DEFAULT_MUON_NS_STEPS,
    OptimizerConfig,
)
from autospire.json_types import JSONObject
from autospire.torch_model.layers import StaticMoEBranch
from autospire.training.checkpoint import valid_checkpoint_values

_FLOAT32_MAX = torch.finfo(torch.float32).max
_ACTIVE_EXPERTS = "optimizer.active_experts"
_EXPERT_STEPS = "optimizer.expert_steps"
_EXPERT_GROUPS = ("character_experts", "scene_experts")
_MUON_NS_COEFFICIENTS = (3.4445, -4.775, 2.0315)
_MUON_EPS = 1e-7
LEARNING_RATE_SCHEDULE_FIELDS = (
    ("learningRateSchedule", "learning_rate_schedule"), ("warmupUpdates", "warmup_updates"),
    ("decayUpdates", "decay_updates"), ("minLearningRateRatio", "min_learning_rate_ratio"),
)
type _Schedule = Callable[[int], float]
type ExpertKey = tuple[str, str, str]
type _SlotTarget = Optimizer | dict[nn.Parameter, dict[str, torch.Tensor]]
type _SlotGroup = tuple[_SlotTarget, nn.Parameter, dict[str, torch.Tensor]]


def expert_key_for_parameter(name: str) -> ExpertKey | None:
    """Return ``(branch, expert_group, expert_name)`` for an expert parameter, or ``None``.

    For 3D ``StaticMoEBranch`` parameters (e.g. ``scene.blocks.0.character_experts.w_in``),
    returns a non-``None`` marker so callers such as ``commit_gradient_step`` avoid
    zero-filling absent expert branches.
    """
    branch = "critic" if (name == "critic" or name.startswith("critic.")) else "actor"
    for group in _EXPERT_GROUPS:
        marker = f".{group}."
        if marker in name:
            expert_name = name.partition(marker)[2].partition(".")[0]
            if expert_name:
                return (branch, group, expert_name)
        elif name.startswith(f"{group}."):
            expert_name = name.removeprefix(f"{group}.").partition(".")[0]
            if expert_name:
                return (branch, group, expert_name)
    return None


class OptimizerConfigError(ValueError):
    """The training or checkpoint settings cannot configure the optimizer."""


_ADAMW_ONLY_PREFIXES: tuple[str, ...] = (
    "critic",
    "entities",
    "scene_encoder",
    "action_head",
)


def _is_adamw_only_path(path: str) -> bool:
    return any(path == prefix or path.startswith(f"{prefix}.") for prefix in _ADAMW_ONLY_PREFIXES)


def muon_parameter_names(model: nn.Module) -> frozenset[str]:
    """Select hidden 2D/3D Actor backbone matrices for Muon, keeping encoders, heads, and Critic on AdamW."""
    names: set[str] = set()
    for path, module in model.named_modules():
        if _is_adamw_only_path(path):
            continue
        if isinstance(module, nn.Linear) and module.weight.ndim == 2 and min(module.weight.shape) > 1:
            name = f"{path}.weight" if path else "weight"
            names.add(name)
        elif isinstance(module, StaticMoEBranch):
            for attr in ("w_in", "w_out"):
                param = getattr(module, attr)
                if param.ndim == 3 and min(param.shape[1:]) > 1:
                    names.add(f"{path}.{attr}" if path else attr)
    return frozenset(names)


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


def _muon_adjust_lr(lr: float, shape: tuple[int, int] | torch.Size) -> float:
    a, b = shape[:2]
    return lr * 0.2 * sqrt(max(a, b))


@torch.no_grad()
def _muon_step_2d_bucket(
    ps: list[torch.Tensor],
    gs: list[torch.Tensor],
    bs: list[torch.Tensor],
    shape: tuple[int, int] | torch.Size,
    dtype: torch.dtype,
    *,
    lr: float,
    weight_decay: float,
    momentum: float,
    nesterov: bool,
    ns_coefficients: tuple[float, float, float],
    eps: float,
    ns_steps: int,
) -> None:
    a, b, c = ns_coefficients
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
    adj_lr = _muon_adjust_lr(lr, shape)
    updates = list(x.to(dtype=dtype).unbind(0))
    torch._foreach_add_(ps, updates, alpha=-adj_lr)


@torch.no_grad()
def _batched_muon_step(muon_opt: torch.optim.Muon) -> None:
    """Shape-grouped batched Newton-Schulz Muon step, state-identical to torch.optim.Muon."""
    for group in muon_opt.param_groups:
        lr = float(group["lr"])
        weight_decay = float(group["weight_decay"])
        momentum = float(group["momentum"])
        nesterov = bool(group["nesterov"])
        ns_coefficients = tuple(group["ns_coefficients"])
        eps = float(group["eps"])
        ns_steps = int(group["ns_steps"])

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
            _muon_step_2d_bucket(
                ps, gs, bs, shape, dtype,
                lr=lr, weight_decay=weight_decay, momentum=momentum, nesterov=nesterov,
                ns_coefficients=ns_coefficients, eps=eps, ns_steps=ns_steps,
            )


def _discover_moe_param_keys(model: nn.Module) -> dict[str, tuple[ExpertKey, ...]]:
    """Map every 3D StaticMoEBranch parameter name to its ordered per-expert ExpertKeys."""
    mapping: dict[str, tuple[ExpertKey, ...]] = {}
    for path, module in model.named_modules():
        if not isinstance(module, StaticMoEBranch):
            continue
        branch = "critic" if (path == "critic" or path.startswith("critic.")) else "actor"
        group = path.rsplit(".", 1)[-1] if path else "experts"
        keys = tuple((branch, group, name) for name in module.names)
        for attr in ("w_in", "w_out"):
            param_name = f"{path}.{attr}" if path else attr
            mapping[param_name] = keys
    return mapping


class MoonlightOptimizer:
    """Composite scheduled Moonlight Muon (2D + 3D StaticMoE) + companion AdamW optimizer."""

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
        self._lr_scale = 1.0
        self.step_count = 0
        self._last_lr = self._scheduled_lr(0)
        self._muon_momentum = float(momentum)
        self._muon_weight_decay = float(weight_decay)
        self._muon_nesterov = bool(nesterov)
        self._muon_ns_steps = int(ns_steps)
        self._adamw_betas = (float(betas[0]), float(betas[1]))
        self._adamw_eps = float(eps)
        self._adamw_weight_decay = float(weight_decay)

        base_muon_params: list[nn.Parameter] = []
        critic_muon_params: list[nn.Parameter] = []
        base_moe_params: list[nn.Parameter] = []
        critic_moe_params: list[nn.Parameter] = []
        base_moe_adamw_params: list[nn.Parameter] = []
        critic_moe_adamw_params: list[nn.Parameter] = []
        base_adamw_params: list[nn.Parameter] = []
        critic_adamw_params: list[nn.Parameter] = []
        self._param_to_name: dict[int, str] = {}
        self._name_to_param: dict[str, nn.Parameter] = {}
        self._muon_names = muon_names
        self._moe_param_keys: dict[str, tuple[ExpertKey, ...]] = _discover_moe_param_keys(model)
        self._expert_by_name: dict[str, ExpertKey] = {}
        self._params_by_expert: dict[ExpertKey, list[nn.Parameter]] = defaultdict(list)
        all_expert_keys: set[ExpertKey] = set()

        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            self._param_to_name[id(param)] = name
            self._name_to_param[name] = param
            is_critic = name == "critic" or name.startswith("critic.")
            if name in self._moe_param_keys:
                all_expert_keys.update(self._moe_param_keys[name])
                if name in muon_names and param.ndim == 3:
                    (critic_moe_params if is_critic else base_moe_params).append(param)
                elif param.ndim == 3:
                    (critic_moe_adamw_params if is_critic else base_moe_adamw_params).append(param)
                else:
                    (critic_adamw_params if is_critic else base_adamw_params).append(param)
                continue
            if (expert_key := expert_key_for_parameter(name)) is not None:
                self._expert_by_name[name] = expert_key
                self._params_by_expert[expert_key].append(param)
                all_expert_keys.add(expert_key)
            if name in muon_names:
                (critic_muon_params if is_critic else base_muon_params).append(param)
            else:
                (critic_adamw_params if is_critic else base_adamw_params).append(param)

        self._expert_keys: tuple[ExpertKey, ...] = tuple(sorted(all_expert_keys))
        self._expert_steps: dict[ExpertKey, int] = dict.fromkeys(self._expert_keys, 0)

        muon_groups = _optimizer_param_groups(base_muon_params, critic_muon_params, self._critic_lr_multiplier)
        self._moe_groups: list[dict[str, Any]] = _optimizer_param_groups(
            base_moe_params, critic_moe_params, self._critic_lr_multiplier,
        )
        for group in self._moe_groups:
            group["lr"] = self._last_lr * float(group.get("lr_scale", 1.0))
        self._moe_state: dict[nn.Parameter, dict[str, torch.Tensor]] = {}

        self._moe_adamw_groups: list[dict[str, Any]] = _optimizer_param_groups(
            base_moe_adamw_params, critic_moe_adamw_params, self._critic_lr_multiplier,
        )
        for group in self._moe_adamw_groups:
            group["lr"] = self._last_lr * float(group.get("lr_scale", 1.0))
        self._moe_adamw_state: dict[nn.Parameter, dict[str, torch.Tensor]] = {}

        adamw_groups = _optimizer_param_groups(base_adamw_params, critic_adamw_params, self._critic_lr_multiplier)
        self.muon = (
            torch.optim.Muon(
                muon_groups, lr=self._last_lr, weight_decay=weight_decay, momentum=momentum,
                nesterov=nesterov, ns_steps=ns_steps, adjust_lr_fn="match_rms_adamw",
            )
            if muon_groups else None
        )
        # PyTorch's CUDA fused AdamW kernel mutates parameters without bumping `_version`,
        # which breaks ComputeBuffer version checks; use multi-tensor foreach AdamW instead.
        self._foreach_adamw = bool(adamw_groups) and all(
            p.is_cuda and p.is_floating_point() for g in adamw_groups for p in g["params"]
        )
        self.adamw = (
            torch.optim.AdamW(
                adamw_groups, lr=self._last_lr, betas=betas, eps=eps, weight_decay=weight_decay,
                foreach=self._foreach_adamw, fused=False,
            )
            if adamw_groups else None
        )
        self._batched_muon = self.muon is not None and all(
            p.is_cuda and p.is_floating_point() for g in muon_groups for p in g["params"]
        )
        self._apply_lr(self._last_lr)

    def _scheduled_lr(self, completed_updates: int) -> float:
        base = self._base_lr if self._ratio is None else self._base_lr * self._ratio(completed_updates)
        return base * self._lr_scale

    def _apply_lr(self, lr: float) -> None:
        self._last_lr = lr
        for sub in (self.muon, self.adamw):
            if sub is not None:
                for group in sub.param_groups:
                    group["lr"] = lr * float(group.get("lr_scale", 1.0))
        for group in (*self._moe_groups, *self._moe_adamw_groups):
            group["lr"] = lr * float(group.get("lr_scale", 1.0))

    @property
    def lr_scale(self) -> float:
        return self._lr_scale

    @lr_scale.setter
    def lr_scale(self, scale: float) -> None:
        self.set_lr_scale(scale)

    def set_lr_scale(self, scale: float) -> None:
        """Dynamically scale the scheduled learning rate (for external AdaptiveLrState control)."""
        if (
            isinstance(scale, bool)
            or not isfinite(scale)
            or scale <= 0.0
            or self._base_lr * scale > _FLOAT32_MAX
            or self._base_lr * scale * self._critic_lr_multiplier > _FLOAT32_MAX
        ):
            raise OptimizerConfigError("lr_scale must be a positive finite number")
        self._lr_scale = float(scale)
        self._apply_lr(self._scheduled_lr(self.step_count))

    @property
    def expert_keys(self) -> tuple[ExpertKey, ...]:
        return self._expert_keys

    @property
    def expert_steps(self) -> dict[ExpertKey, int]:
        return dict(self._expert_steps)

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
        for group in (*self._moe_groups, *self._moe_adamw_groups):
            for p in group["params"]:
                if p.grad is not None:
                    if set_to_none:
                        p.grad = None
                    else:
                        p.grad.zero_()

    @torch.no_grad()
    def _step_moe_muon(self) -> set[ExpertKey]:
        """Run independent Newton-Schulz Muon only on active non-zero-gradient slices of 3D StaticMoEBranch weights."""
        active_experts: set[ExpertKey] = set()
        if not self._moe_groups:
            return active_experts

        grad_entries: list[tuple[dict[str, Any], nn.Parameter, torch.Tensor, int]] = []
        masks: list[torch.Tensor] = []
        for group in self._moe_groups:
            for p in group["params"]:
                grad = p.grad
                if grad is None:
                    continue
                grad_entries.append((group, p, grad, int(p.shape[0])))
                masks.append((grad != 0).flatten(1).any(dim=1))
        if not grad_entries:
            return active_experts

        # One single tiny D2H transfer for every 3D MoE parameter across all layers.
        # Union active experts across w_in/w_out of the same (branch, group) so a zero-init
        # w_out on step 1 still steps its companion w_in (which received an all-zero grad tensor)
        # while leaving truly absent experts 100% untouched.
        flat_active = torch.cat(masks).cpu().tolist()
        offset = 0
        for _group, p, _grad, num_experts in grad_entries:
            flags = flat_active[offset : offset + num_experts]
            offset += num_experts
            keys = self._moe_param_keys[self._param_to_name[id(p)]]
            for e, is_active in enumerate(flags):
                if is_active:
                    active_experts.add(keys[e])

        if not active_experts:
            return active_experts

        buckets: dict[
            tuple[float, tuple[int, int], torch.dtype],
            tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]],
        ] = defaultdict(lambda: ([], [], []))

        for group, p, grad, _num_experts in grad_entries:
            name = self._param_to_name[id(p)]
            keys = self._moe_param_keys[name]
            active_slices = [e for e, ek in enumerate(keys) if ek in active_experts]
            if not active_slices:
                continue
            state = self._moe_state.get(p)
            if state is None:
                buf = torch.zeros_like(grad, memory_format=torch.preserve_format)
                self._moe_state[p] = {"momentum_buffer": buf}
            else:
                buf = state["momentum_buffer"]
            lr = float(group["lr"])
            slice_shape = (int(p.shape[1]), int(p.shape[2]))
            ps, gs, bs = buckets[(lr, slice_shape, p.dtype)]
            for e in active_slices:
                ps.append(p[e])
                gs.append(grad[e])
                bs.append(buf[e])

        for (lr, slice_shape, dtype), (ps, gs, bs) in buckets.items():
            _muon_step_2d_bucket(
                ps, gs, bs, slice_shape, dtype,
                lr=lr,
                weight_decay=self._muon_weight_decay,
                momentum=self._muon_momentum,
                nesterov=self._muon_nesterov,
                ns_coefficients=_MUON_NS_COEFFICIENTS,
                eps=_MUON_EPS,
                ns_steps=self._muon_ns_steps,
            )
        return active_experts

    @torch.no_grad()
    def _step_moe_adamw(self) -> set[ExpertKey]:
        """Run decoupled AdamW only on active non-zero-gradient slices of 3D StaticMoEBranch weights."""
        active_experts: set[ExpertKey] = set()
        if not self._moe_adamw_groups:
            return active_experts

        grad_entries: list[tuple[dict[str, Any], nn.Parameter, torch.Tensor, int]] = []
        masks: list[torch.Tensor] = []
        for group in self._moe_adamw_groups:
            for p in group["params"]:
                grad = p.grad
                if grad is None:
                    continue
                grad_entries.append((group, p, grad, int(p.shape[0])))
                masks.append((grad != 0).flatten(1).any(dim=1))
        if not grad_entries:
            return active_experts

        flat_active = torch.cat(masks).cpu().tolist()
        offset = 0
        for _group, p, _grad, num_experts in grad_entries:
            flags = flat_active[offset : offset + num_experts]
            offset += num_experts
            keys = self._moe_param_keys[self._param_to_name[id(p)]]
            for e, is_active in enumerate(flags):
                if is_active:
                    active_experts.add(keys[e])
        if not active_experts:
            return active_experts

        beta1, beta2 = self._adamw_betas
        eps = self._adamw_eps
        wd = self._adamw_weight_decay
        buckets: dict[
            tuple[float, int],
            tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]],
        ] = defaultdict(lambda: ([], [], [], []))

        for group, p, grad, _num_experts in grad_entries:
            name = self._param_to_name[id(p)]
            keys = self._moe_param_keys[name]
            active_slices = [(e, ek) for e, ek in enumerate(keys) if ek in active_experts]
            if not active_slices:
                continue
            state = self._moe_adamw_state.get(p)
            if state is None:
                exp_avg = torch.zeros_like(grad, memory_format=torch.preserve_format)
                exp_avg_sq = torch.zeros_like(grad, memory_format=torch.preserve_format)
                self._moe_adamw_state[p] = {"exp_avg": exp_avg, "exp_avg_sq": exp_avg_sq}
            else:
                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]
            lr = float(group["lr"])
            for e, ek in active_slices:
                step_e = self._expert_steps[ek] + 1
                ps, gs, ms, vs = buckets[(lr, step_e)]
                ps.append(p[e])
                gs.append(grad[e])
                ms.append(exp_avg[e])
                vs.append(exp_avg_sq[e])

        for (lr, step_e), (ps, gs, ms, vs) in buckets.items():
            if wd != 0.0:
                torch._foreach_mul_(ps, 1.0 - lr * wd)
            torch._foreach_lerp_(ms, gs, 1.0 - beta1)
            torch._foreach_mul_(vs, beta2)
            torch._foreach_addcmul_(vs, gs, gs, value=1.0 - beta2)
            bc1 = 1.0 - beta1**step_e
            bc2 = 1.0 - beta2**step_e
            denom = torch._foreach_sqrt(vs)
            torch._foreach_div_(denom, sqrt(bc2))
            torch._foreach_add_(denom, eps)
            torch._foreach_addcdiv_(ps, ms, denom, value=-(lr / bc1))
        return active_experts

    def step(self) -> None:
        lr = self._scheduled_lr(self.step_count)
        self._apply_lr(lr)
        active_this_step: set[ExpertKey] = {
            key
            for key, params in self._params_by_expert.items()
            if any(param.grad is not None for param in params)
        }
        if self.muon is not None:
            if self._batched_muon:
                _batched_muon_step(self.muon)
            else:
                self.muon.step()
        active_this_step.update(self._step_moe_muon())
        active_this_step.update(self._step_moe_adamw())
        if self.adamw is not None:
            self.adamw.step()
        for key in active_this_step:
            self._expert_steps[key] += 1
        self.step_count += 1

    def state_tensors(self, *, training_checkpoint: bool = False) -> dict[str, torch.Tensor]:
        views = self.state_views(training_checkpoint=training_checkpoint)
        return {name: value.clone() for name, value in views.items()}

    def state_views(self, *, training_checkpoint: bool = False) -> dict[str, torch.Tensor]:
        """Borrow live slots until the next update, including per-expert presence and steps for durable checkpoints."""
        tensors: dict[str, torch.Tensor] = {
            "optimizer.step": torch.tensor(self.step_count, dtype=torch.int64),
        }
        if self.muon is not None:
            for param, state in self.muon.state.items():
                name = self._param_to_name[id(param)]
                for key, value in state.items():
                    if isinstance(value, torch.Tensor):
                        tensors[f"muon.{name}.{key}"] = value.detach()
        for param, state in self._moe_state.items():
            name = self._param_to_name[id(param)]
            for key, value in state.items():
                if isinstance(value, torch.Tensor):
                    tensors[f"muon.{name}.{key}"] = value.detach()
        for param, state in self._moe_adamw_state.items():
            name = self._param_to_name[id(param)]
            for key, value in state.items():
                if isinstance(value, torch.Tensor):
                    tensors[f"adamw.{name}.{key}"] = value.detach()
        if self.adamw is not None:
            for param, state in self.adamw.state.items():
                name = self._param_to_name[id(param)]
                for key, value in state.items():
                    if isinstance(value, torch.Tensor):
                        tensors[f"adamw.{name}.{key}"] = value.detach()
        if self._expert_keys:
            active: set[ExpertKey] = {
                key for name, key in self._expert_by_name.items()
                if f"muon.{name}.momentum_buffer" in tensors or f"adamw.{name}.exp_avg_sq" in tensors
            }
            for name, keys in self._moe_param_keys.items():
                if f"muon.{name}.momentum_buffer" in tensors or f"adamw.{name}.exp_avg_sq" in tensors:
                    for key in keys:
                        if self._expert_steps[key] > 0:
                            active.add(key)
            tensors[_EXPERT_STEPS] = torch.tensor(
                [self._expert_steps[key] if key in active else 0 for key in self._expert_keys],
                dtype=torch.int64,
            )
            if training_checkpoint:
                tensors[_ACTIVE_EXPERTS] = torch.tensor(
                    [key in active for key in self._expert_keys], dtype=torch.bool,
                )
        return tensors

    def _validate_slots(
        self, tensors: Mapping[str, torch.Tensor], step: int, *, training_checkpoint: bool, check_values: bool,
    ) -> tuple[list[_SlotGroup], dict[ExpertKey, int]]:
        remaining = dict(tensors)
        del remaining["optimizer.step"]
        active: set[ExpertKey] = set()
        has_any_actor_slot = any(
            k.startswith(("muon.", "adamw.")) and not k.startswith(("muon.critic.", "adamw.critic."))
            for k in remaining
        )
        has_critic_params = any(
            n == "critic" or n.startswith("critic.") for n in self._name_to_param
        )
        counts: dict[tuple[str, ExpertKey | None], int] = {}
        if has_critic_params:
            counts[("critic", None)] = step
        else:
            counts[("actor", None)] = step
        restored_expert_steps: dict[ExpertKey, int] = dict.fromkeys(self._expert_keys, 0)
        has_explicit_expert_steps = False
        if self._expert_keys:
            keys = self._expert_keys
            if training_checkpoint:
                mask = remaining.pop(_ACTIVE_EXPERTS, None)
                if mask is None or mask.dtype != torch.bool or mask.shape != (len(keys),):
                    raise OptimizerConfigError(f"Expected {_ACTIVE_EXPERTS} to be a boolean vector for {keys}")
                step_vec = remaining.pop(_EXPERT_STEPS, None)
                if step_vec is None or step_vec.dtype != torch.int64 or step_vec.shape != (len(keys),):
                    raise OptimizerConfigError(f"Expected {_EXPERT_STEPS} to be an int64 vector for {keys}")
                for key, used, local_step in zip(keys, mask.tolist(), step_vec.tolist(), strict=True):
                    if not used:
                        if local_step != 0:
                            raise OptimizerConfigError(
                                f"Checkpoint {_EXPERT_STEPS} for {key} must be 0 when inactive, got {local_step}"
                            )
                        continue
                    if not step:
                        raise OptimizerConfigError(f"Unexpected {_ACTIVE_EXPERTS} at optimizer.step=0")
                    if not 1 <= local_step <= step:
                        raise OptimizerConfigError(
                            f"Checkpoint {_EXPERT_STEPS} for {key} is {local_step}, expected in [1, {step}]"
                        )
                    active.add(key)
                    counts[(key[0], key)] = local_step
                    restored_expert_steps[key] = local_step
                has_explicit_expert_steps = True
            elif _EXPERT_STEPS in remaining:
                step_vec = remaining.pop(_EXPERT_STEPS)
                if step_vec.dtype != torch.int64 or step_vec.shape != (len(keys),):
                    raise OptimizerConfigError(f"Expected {_EXPERT_STEPS} to be an int64 vector for {keys}")
                for key, local_step in zip(keys, step_vec.tolist(), strict=True):
                    if not 0 <= local_step <= step:
                        raise OptimizerConfigError(
                            f"Checkpoint {_EXPERT_STEPS} for {key} is {local_step}, expected in [0, {step}]"
                        )
                    restored_expert_steps[key] = local_step
                has_explicit_expert_steps = True

        groups: list[_SlotGroup] = []
        for name, param in self._name_to_param.items():
            muon = name in self._muon_names
            if name in self._moe_param_keys and muon and param.ndim == 3:
                branch_keys = self._moe_param_keys[name]
                slot_key = f"muon.{name}.momentum_buffer"
                if not step or (training_checkpoint and not any(k in active for k in branch_keys)):
                    continue
                if not training_checkpoint and slot_key not in remaining:
                    continue
                value = remaining.pop(slot_key, None)
                if value is None:
                    raise OptimizerConfigError(f"Missing optimizer slot {slot_key}")
                if value.shape != param.shape or value.dtype != torch.float32:
                    raise OptimizerConfigError(
                        f"Checkpoint {slot_key} has {value.dtype} {tuple(value.shape)}, "
                        f"expected float32 {tuple(param.shape)}"
                    )
                if check_values and not valid_checkpoint_values(value):
                    raise OptimizerConfigError(f"Expected {slot_key} to be finite")
                if training_checkpoint:
                    for slice_idx, ek in enumerate(branch_keys):
                        if ek not in active and torch.count_nonzero(value[slice_idx]) != 0:
                            raise OptimizerConfigError(
                                f"Checkpoint {slot_key}[{slice_idx}] for inactive expert {ek} must be zero"
                            )
                elif not has_explicit_expert_steps:
                    for slice_idx, ek in enumerate(branch_keys):
                        if restored_expert_steps[ek] == 0 and torch.count_nonzero(value[slice_idx]) != 0:
                            restored_expert_steps[ek] = step
                groups.append((self._moe_state, param, {"momentum_buffer": value}))
                continue

            if name in self._moe_param_keys and not muon and param.ndim == 3:
                branch_keys = self._moe_param_keys[name]
                avg_key = f"adamw.{name}.exp_avg"
                sq_key = f"adamw.{name}.exp_avg_sq"
                if not step or (training_checkpoint and not any(k in active for k in branch_keys)):
                    continue
                if not training_checkpoint and avg_key not in remaining and sq_key not in remaining:
                    continue
                values_3d: dict[str, torch.Tensor] = {}
                for slot, slot_key in (("exp_avg", avg_key), ("exp_avg_sq", sq_key)):
                    value = remaining.pop(slot_key, None)
                    if value is None:
                        raise OptimizerConfigError(f"Missing optimizer slot {slot_key}")
                    if value.shape != param.shape or value.dtype != torch.float32:
                        raise OptimizerConfigError(
                            f"Checkpoint {slot_key} has {value.dtype} {tuple(value.shape)}, "
                            f"expected float32 {tuple(param.shape)}"
                        )
                    second_moment = slot == "exp_avg_sq"
                    if check_values and not valid_checkpoint_values(value, nonnegative=second_moment):
                        required = "finite and nonnegative" if second_moment else "finite"
                        raise OptimizerConfigError(f"Expected {slot_key} to be {required}")
                    if training_checkpoint:
                        for slice_idx, ek in enumerate(branch_keys):
                            if ek not in active and torch.count_nonzero(value[slice_idx]) != 0:
                                raise OptimizerConfigError(
                                    f"Checkpoint {slot_key}[{slice_idx}] for inactive expert {ek} must be zero"
                                )
                    elif not has_explicit_expert_steps and second_moment:
                        for slice_idx, ek in enumerate(branch_keys):
                            if restored_expert_steps[ek] == 0 and torch.count_nonzero(value[slice_idx]) != 0:
                                restored_expert_steps[ek] = step
                    values_3d[slot] = value
                groups.append((self._moe_adamw_state, param, values_3d))
                continue

            prefix = f"{'muon' if muon else 'adamw'}.{name}"
            slots = ("momentum_buffer",) if muon else ("exp_avg", "exp_avg_sq", "step")
            expert_key = self._expert_by_name.get(name)
            branch = "critic" if (name == "critic" or name.startswith("critic.")) else "actor"
            # RLOO fills missing ordinary gradients with zeros; absent experts and frozen Actor
            # parameters during Critic-only warmup may skip optimizer state creation.
            if not step or (training_checkpoint and expert_key is not None and expert_key not in active):
                continue
            has_any_slot = any(f"{prefix}.{slot}" in remaining for slot in slots)
            if not has_any_slot:
                if not training_checkpoint:
                    continue
                if branch == "actor" and expert_key is None and not has_any_actor_slot:
                    continue
            local = 0
            if not muon:
                local = _read_adamw_step(remaining, f"{prefix}.step")
                if not 1 <= local <= step:
                    raise OptimizerConfigError(f"Checkpoint {prefix}.step={local} must be in [1, {step}]")
                count_key = (branch, expert_key)
                if training_checkpoint and local != counts.setdefault(count_key, local):
                    raise OptimizerConfigError(f"Checkpoint {prefix}.step={local}, expected {counts[count_key]}")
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
            if not training_checkpoint and not has_explicit_expert_steps and expert_key is not None:
                if not muon:
                    restored_expert_steps[expert_key] = local
                elif restored_expert_steps[expert_key] == 0:
                    restored_expert_steps[expert_key] = step
            sub = self.muon if muon else self.adamw
            assert sub is not None
            groups.append((sub, param, values))
        if remaining:
            raise OptimizerConfigError(f"Unexpected optimizer slot {min(remaining)}")
        return groups, restored_expert_steps

    def load_state_tensors(
        self, tensors: Mapping[str, torch.Tensor], *, expected_updates: int | None = None, rollback_lr: float | None = None,
        training_checkpoint: bool = False,
    ) -> None:
        step = _optimizer_step(tensors, expected_updates)
        groups, restored_expert_steps = self._validate_slots(
            tensors, step, training_checkpoint=training_checkpoint, check_values=rollback_lr is None,
        )
        for _, param, slots in groups:
            for slot, value in slots.items():
                device = param.device if slot != "step" else torch.device("cpu")
                slots[slot] = value.detach().to(device=device, copy=True)
        if self.muon is not None:
            self.muon.state.clear()
        self._moe_state.clear()
        self._moe_adamw_state.clear()
        if self.adamw is not None:
            self.adamw.state.clear()
        self.step_count = step
        self._expert_steps = restored_expert_steps
        for target, param, slots in groups:
            if isinstance(target, dict):
                target[param] = slots
            else:
                target.state[param] = slots
        self._apply_lr(self._scheduled_lr(self.step_count) if rollback_lr is None else rollback_lr)

    def all_state_tensors(self) -> list[torch.Tensor]:
        out: list[torch.Tensor] = []
        for sub in (self.muon, self.adamw):
            if sub is not None:
                for state in sub.state.values():
                    for value in state.values():
                        if isinstance(value, torch.Tensor):
                            out.append(value)
        for state in (*self._moe_state.values(), *self._moe_adamw_state.values()):
            for value in state.values():
                if isinstance(value, torch.Tensor):
                    out.append(value)
        return out


def make_optimizer(model: nn.Module, config: OptimizerConfig | JSONObject) -> MoonlightOptimizer:
    """Build the Moonlight Muon + 3D StaticMoE Muon + companion AdamW optimizer from training settings."""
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
        momentum=DEFAULT_MUON_MOMENTUM,
        weight_decay=cfg.weight_decay,
        nesterov=DEFAULT_MUON_NESTEROV,
        ns_steps=DEFAULT_MUON_NS_STEPS,
        betas=DEFAULT_ADAM_BETAS,
        eps=DEFAULT_ADAM_EPSILON,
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
