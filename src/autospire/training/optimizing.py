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

_ACTIVE_EXPERTS = "optimizer.active_experts"
_EXPERT_STEPS = "optimizer.expert_steps"
_EXPERT_GROUPS = ("character_experts", "scene_experts")
_MUON_NS_COEFFICIENTS = (3.4445, -4.775, 2.0315)
_MUON_EPS = 1e-7
LEARNING_RATE_SCHEDULE_FIELDS = (
    ("learningRateSchedule", "learning_rate_schedule"), ("warmupUpdates", "warmup_updates"),
    ("decayUpdates", "decay_updates"), ("minLearningRateRatio", "min_learning_rate_ratio"),
    ("adaptiveKlTarget", "adaptive_kl_target"),
    ("adaptiveKlMinLearningRate", "adaptive_kl_min_learning_rate"),
    ("adaptiveKlMaxLearningRate", "adaptive_kl_max_learning_rate"),
    ("adaptiveKlFactor", "adaptive_kl_factor"),
    ("adaptiveKlIncreaseFactor", "adaptive_kl_increase_factor"),
    ("adaptiveKlEmaDecay", "adaptive_kl_ema_decay"),
    ("adaptiveKlCooldownRounds", "adaptive_kl_cooldown_rounds"),
    ("adaptiveKlIncreasePatience", "adaptive_kl_increase_patience"),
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
    if name in ("constant", "adaptive_kl"):
        if not warmup:
            return None
        return lambda step: min(step + 1, warmup) / warmup
    assert config.decay_updates is not None
    assert config.min_learning_rate_ratio is not None
    decay = config.decay_updates
    floor = config.min_learning_rate_ratio

    def decay_ratio(elapsed: int) -> float:
        if name == "cosine_restarts":
            if elapsed < decay:
                return floor + 0.5 * (1.0 - floor) * (1.0 + cos(pi * elapsed / decay))
            pos = elapsed % decay
            ramp = min(warmup, decay - 1)
            if ramp > 0 and pos < ramp:
                return floor + (1.0 - floor) * (pos / ramp)
            cosine_span = max(1, decay - ramp)
            return floor + 0.5 * (1.0 - floor) * (1.0 + cos(pi * (pos - ramp) / cosine_span))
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
    actor: list[nn.Parameter], critic: list[nn.Parameter],
) -> list[dict[str, Any]]:
    # Even equal base rates diverge while the Actor is frozen for Critic calibration.
    return [
        {"params": params, "branch": branch}
        for branch, params in (("actor", actor), ("critic", critic))
        if params
    ]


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


def _validate_3d_moe_slot(
    remaining: dict[str, torch.Tensor],
    param: nn.Parameter,
    branch_keys: tuple[ExpertKey, ...],
    slot_key: str,
    *,
    active: set[ExpertKey],
    training_checkpoint: bool,
    check_values: bool,
    nonnegative: bool = False,
) -> torch.Tensor:
    value = remaining.pop(slot_key, None)
    if value is None:
        raise OptimizerConfigError(f"Missing optimizer slot {slot_key}")
    if value.shape != param.shape or value.dtype != torch.float32:
        raise OptimizerConfigError(
            f"Checkpoint {slot_key} has {value.dtype} {tuple(value.shape)}, "
            f"expected float32 {tuple(param.shape)}"
        )
    if check_values and not valid_checkpoint_values(value, nonnegative=nonnegative):
        required = "finite and nonnegative" if nonnegative else "finite"
        raise OptimizerConfigError(f"Expected {slot_key} to be {required}")
    if training_checkpoint:
        for slice_idx, ek in enumerate(branch_keys):
            if ek not in active and torch.count_nonzero(value[slice_idx]) != 0:
                raise OptimizerConfigError(
                    f"Checkpoint {slot_key}[{slice_idx}] for inactive expert {ek} must be zero"
                )
    return value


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
        critic_base_lr: float | None = None,
        adaptive_kl: tuple[float, float, float, float, float, float, int, int] | None = None,
    ) -> None:
        self._base_lr = float(base_lr)
        self._adaptive_kl = adaptive_kl
        self._adaptive_lr = float(base_lr)
        self._adaptive_kl_ema: float | None = None
        self._adaptive_kl_cooldown = 0
        self._adaptive_kl_low_streak = 0
        self._critic_lr_multiplier = float(critic_lr_multiplier)
        self._critic_base_lr = None if critic_base_lr is None else float(critic_base_lr)
        self._ratio = ratio
        self.step_count = 0
        self.actor_step_count = 0
        self.critic_step_count = 0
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

        self._actor_params = (*base_muon_params, *base_adamw_params, *base_moe_params, *base_moe_adamw_params)
        self._critic_params = (*critic_muon_params, *critic_adamw_params, *critic_moe_params, *critic_moe_adamw_params)
        self._moe_groups = _optimizer_param_groups(base_moe_params, critic_moe_params)
        self._moe_state: dict[nn.Parameter, dict[str, torch.Tensor]] = {}
        self._moe_adamw_groups = _optimizer_param_groups(base_moe_adamw_params, critic_moe_adamw_params)
        self._moe_adamw_state: dict[nn.Parameter, dict[str, torch.Tensor]] = {}

        muon_groups = _optimizer_param_groups(base_muon_params, critic_muon_params)
        adamw_groups = _optimizer_param_groups(base_adamw_params, critic_adamw_params)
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
        self._apply_rates(0, 0)

    def _scheduled_lr(self, completed_updates: int) -> float:
        base = self._adaptive_lr if self._adaptive_kl is not None else self._base_lr
        return base if self._ratio is None else base * self._ratio(completed_updates)

    def _scheduled_critic_lr(self, completed_updates: int) -> float:
        if self._critic_base_lr is not None:
            return self._critic_base_lr if self._ratio is None else self._critic_base_lr * self._ratio(completed_updates)
        return self._scheduled_lr(completed_updates) * self._critic_lr_multiplier

    def observe_kl(self, approx_kl: float | None, *, kl_early_stop: bool = False) -> float | None:
        """Adjust adaptive_kl Actor LR using accepted update_kl EMA (stop peaks excluded from EMA)."""
        if self._adaptive_kl is None:
            return None
        target, min_lr, max_lr, factor, ema_decay, inc_factor, cooldown_rounds, inc_patience = self._adaptive_kl
        lr = self._adaptive_lr
        if kl_early_stop:
            # Never feed stop spikes into the accepted-update EMA; drop once and enforce rise cooldown.
            lr = max(min_lr, lr / (factor * factor))
            self._adaptive_kl_cooldown = cooldown_rounds
            self._adaptive_kl_low_streak = 0
        elif approx_kl is not None and isfinite(approx_kl):
            raw_kl = float(approx_kl)
            if self._adaptive_kl_ema is None or ema_decay == 0.0:
                self._adaptive_kl_ema = raw_kl
            else:
                self._adaptive_kl_ema = ema_decay * self._adaptive_kl_ema + (1.0 - ema_decay) * raw_kl
            smoothed_kl = self._adaptive_kl_ema
            in_cooldown = self._adaptive_kl_cooldown > 0
            if in_cooldown:
                self._adaptive_kl_cooldown -= 1
            if smoothed_kl > 1.5 * target and raw_kl > target:
                lr = max(min_lr, lr / factor)
                self._adaptive_kl_low_streak = 0
            elif not in_cooldown and smoothed_kl < 0.5 * target and raw_kl < target:
                self._adaptive_kl_low_streak += 1
                if self._adaptive_kl_low_streak >= inc_patience:
                    lr = min(max_lr, lr * inc_factor)
                    self._adaptive_kl_low_streak = 0
            else:
                self._adaptive_kl_low_streak = 0
        if lr != self._adaptive_lr:
            self._adaptive_lr = lr
            self._apply_rates(self.actor_step_count, self.critic_step_count)
        return self._adaptive_lr

    @torch.no_grad()
    def reset_character_adapter_state(self, model: nn.Module, character_index: int) -> int:
        """Zero AdamW momentum slots ONLY for one character's strategic ActionHead adapter slices."""
        action_head = getattr(model, "action_head", None)
        if action_head is None or self.adamw is None:
            return 0
        if not hasattr(action_head, "character_adapter_slot_range"):
            return 0
        num_chars = int(getattr(action_head, "num_characters", 0))
        if not 0 <= character_index < num_chars:
            return 0
        lo, hi = action_head.character_adapter_slot_range(character_index)
        reset_count = 0
        for attr in ("strategy_adapter_down", "strategy_adapter_up", "strategy_adapter_score"):
            param = getattr(action_head, attr, None)
            if param is None:
                continue
            state = self.adamw.state.get(param)
            if not state:
                continue
            for slot_name in ("exp_avg", "exp_avg_sq"):
                buf = state.get(slot_name)
                if isinstance(buf, torch.Tensor) and buf.ndim >= 1 and 0 <= lo < hi <= buf.shape[0]:
                    buf[lo:hi].zero_()
            reset_count += 1
        return reset_count

    def _apply_rates(self, actor_step: int, critic_step: int) -> None:
        """Use the one-based index of each branch's update. Before its first update show the initial rate."""
        self._last_lr = self._scheduled_lr(max(0, actor_step - 1))
        self._last_critic_lr = self._scheduled_critic_lr(max(0, critic_step - 1))
        for groups in (
            self.muon.param_groups if self.muon else (),
            self.adamw.param_groups if self.adamw else (),
            self._moe_groups, self._moe_adamw_groups,
        ):
            for group in groups:
                group["lr"] = self._last_critic_lr if group["branch"] == "critic" else self._last_lr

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
        return self._last_critic_lr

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

    def _collect_active_moe_experts(
        self, groups: list[dict[str, Any]],
    ) -> tuple[list[tuple[dict[str, Any], nn.Parameter, torch.Tensor]], set[ExpertKey]]:
        """Collect 3D MoE parameters with gradients and find active experts via one tiny D2H transfer."""
        if not groups:
            return [], set()

        grad_entries: list[tuple[dict[str, Any], nn.Parameter, torch.Tensor]] = []
        masks: list[torch.Tensor] = []
        for group in groups:
            for p in group["params"]:
                grad = p.grad
                if grad is None:
                    continue
                grad_entries.append((group, p, grad))
                masks.append((grad != 0).flatten(1).any(dim=1))
        if not grad_entries:
            return [], set()

        # One single tiny D2H transfer for every 3D MoE parameter across all layers.
        # Union active experts across w_in/w_out of the same (branch, group) so a zero-init
        # w_out on step 1 still steps its companion w_in (which received an all-zero grad tensor)
        # while leaving truly absent experts 100% untouched.
        flat_active = torch.cat(masks).cpu().tolist()
        active_experts: set[ExpertKey] = set()
        offset = 0
        for _group, p, _grad in grad_entries:
            num_experts = int(p.shape[0])
            flags = flat_active[offset : offset + num_experts]
            offset += num_experts
            keys = self._moe_param_keys[self._param_to_name[id(p)]]
            for e, is_active in enumerate(flags):
                if is_active:
                    active_experts.add(keys[e])
        return grad_entries, active_experts

    @torch.no_grad()
    def _step_moe_muon(self) -> set[ExpertKey]:
        """Run independent Newton-Schulz Muon only on active non-zero-gradient slices of 3D StaticMoEBranch weights."""
        grad_entries, active_experts = self._collect_active_moe_experts(self._moe_groups)
        if not active_experts:
            return active_experts

        buckets: dict[
            tuple[float, tuple[int, int], torch.dtype],
            tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]],
        ] = defaultdict(lambda: ([], [], []))

        for group, p, grad in grad_entries:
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
        grad_entries, active_experts = self._collect_active_moe_experts(self._moe_adamw_groups)
        if not active_experts:
            return active_experts

        beta1, beta2 = self._adamw_betas
        eps = self._adamw_eps
        wd = self._adamw_weight_decay
        buckets: dict[
            tuple[float, int],
            tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]],
        ] = defaultdict(lambda: ([], [], [], []))

        for group, p, grad in grad_entries:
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
        actor_update = any(param.grad is not None for param in self._actor_params)
        critic_update = any(param.grad is not None for param in self._critic_params)
        if not actor_update and not critic_update:
            return
        self._apply_rates(self.actor_step_count + actor_update, self.critic_step_count + critic_update)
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
        self.actor_step_count += actor_update
        self.critic_step_count += critic_update

    def state_tensors(self, *, training_checkpoint: bool = False) -> dict[str, torch.Tensor]:
        views = self.state_views(training_checkpoint=training_checkpoint)
        return {name: value.clone() for name, value in views.items()}

    def state_views(self, *, training_checkpoint: bool = False) -> dict[str, torch.Tensor]:
        """Borrow live slots until the next update, including per-expert presence and steps for durable checkpoints."""
        tensors: dict[str, torch.Tensor] = {
            "optimizer.step": torch.tensor(self.step_count, dtype=torch.int64),
            "optimizer.actor_step": torch.tensor(self.actor_step_count, dtype=torch.int64),
            "optimizer.critic_step": torch.tensor(self.critic_step_count, dtype=torch.int64),
        }
        if self._adaptive_kl is not None:
            tensors["optimizer.adaptive_lr"] = torch.tensor(self._adaptive_lr, dtype=torch.float64)
            if self._adaptive_kl_ema is not None:
                tensors["optimizer.adaptive_kl_ema"] = torch.tensor(self._adaptive_kl_ema, dtype=torch.float64)
            if self._adaptive_kl_cooldown:
                tensors["optimizer.adaptive_kl_cooldown"] = torch.tensor(self._adaptive_kl_cooldown, dtype=torch.int64)
            if self._adaptive_kl_low_streak:
                tensors["optimizer.adaptive_kl_low_streak"] = torch.tensor(self._adaptive_kl_low_streak, dtype=torch.int64)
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
        self, tensors: Mapping[str, torch.Tensor], branch_steps: Mapping[str, int], *,
        training_checkpoint: bool, check_values: bool,
    ) -> tuple[list[_SlotGroup], dict[ExpertKey, int]]:
        remaining = dict(tensors)
        del remaining["optimizer.step"], remaining["optimizer.actor_step"], remaining["optimizer.critic_step"]
        remaining.pop("optimizer.adaptive_lr", None)
        remaining.pop("optimizer.adaptive_kl_ema", None)
        remaining.pop("optimizer.adaptive_kl_cooldown", None)
        remaining.pop("optimizer.adaptive_kl_low_streak", None)
        active: set[ExpertKey] = set()
        restored_expert_steps: dict[ExpertKey, int] = dict.fromkeys(self._expert_keys, 0)
        if self._expert_keys:
            keys = self._expert_keys
            step_vec = remaining.pop(_EXPERT_STEPS, None)
            if step_vec is None or step_vec.dtype != torch.int64 or step_vec.shape != (len(keys),):
                raise OptimizerConfigError(f"Expected {_EXPERT_STEPS} to be an int64 vector for {keys}")
            for key, local_step in zip(keys, step_vec.tolist(), strict=True):
                limit = branch_steps[key[0]]
                if not 0 <= local_step <= limit:
                    raise OptimizerConfigError(
                        f"Checkpoint {_EXPERT_STEPS} for {key} is {local_step}, expected in [0, {limit}]"
                    )
                if local_step:
                    active.add(key)
                    restored_expert_steps[key] = local_step
            if training_checkpoint:
                mask = remaining.pop(_ACTIVE_EXPERTS, None)
                if mask is None or mask.dtype != torch.bool or mask.shape != (len(keys),):
                    raise OptimizerConfigError(f"Expected {_ACTIVE_EXPERTS} to be a boolean vector for {keys}")
                for key, used in zip(keys, mask.tolist(), strict=True):
                    if used != (key in active):
                        raise OptimizerConfigError(f"Checkpoint {_ACTIVE_EXPERTS} disagrees with {_EXPERT_STEPS} for {key}")

        groups: list[_SlotGroup] = []
        for name, param in self._name_to_param.items():
            branch = "critic" if (name == "critic" or name.startswith("critic.")) else "actor"
            step = branch_steps[branch]
            muon = name in self._muon_names
            if name in self._moe_param_keys and param.ndim == 3:
                branch_keys = self._moe_param_keys[name]
                slot_specs = (
                    (("momentum_buffer", f"muon.{name}.momentum_buffer", False),)
                    if muon
                    else (
                        ("exp_avg", f"adamw.{name}.exp_avg", False),
                        ("exp_avg_sq", f"adamw.{name}.exp_avg_sq", True),
                    )
                )
                if not step or (training_checkpoint and not any(k in active for k in branch_keys)):
                    continue
                if not training_checkpoint and not any(slot_key in remaining for _, slot_key, _ in slot_specs):
                    continue
                values_3d = {
                    slot: _validate_3d_moe_slot(
                        remaining,
                        param,
                        branch_keys,
                        slot_key,
                        active=active,
                        training_checkpoint=training_checkpoint,
                        check_values=check_values,
                        nonnegative=nonnegative,
                    )
                    for slot, slot_key, nonnegative in slot_specs
                }
                groups.append((self._moe_state if muon else self._moe_adamw_state, param, values_3d))
                continue

            prefix = f"{'muon' if muon else 'adamw'}.{name}"
            slots = ("momentum_buffer",) if muon else ("exp_avg", "exp_avg_sq", "step")
            expert_key = self._expert_by_name.get(name)
            if not step or (training_checkpoint and expert_key is not None and expert_key not in active):
                continue
            if not training_checkpoint and not any(f"{prefix}.{slot}" in remaining for slot in slots):
                continue
            if not muon:
                local = _read_adamw_step(remaining, f"{prefix}.step")
                expected = restored_expert_steps[expert_key] if expert_key is not None else step
                if not 1 <= local <= expected or (training_checkpoint and local != expected):
                    raise OptimizerConfigError(f"Checkpoint {prefix}.step={local}, expected {expected}")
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
        return groups, restored_expert_steps

    def load_state_tensors(
        self, tensors: Mapping[str, torch.Tensor], *, expected_updates: int | None = None, rollback: bool = False,
        training_checkpoint: bool = False,
    ) -> None:
        step = _optimizer_step(tensors, expected_updates)
        actor_step = _read_step(tensors, "optimizer.actor_step")
        critic_step = _read_step(tensors, "optimizer.critic_step")
        if not 0 <= actor_step <= step or (actor_step and not self._actor_params):
            raise OptimizerConfigError(f"Invalid optimizer.actor_step={actor_step} at optimizer.step={step}")
        if not 0 <= critic_step <= step or (critic_step and not self._critic_params):
            raise OptimizerConfigError(f"Invalid optimizer.critic_step={critic_step} at optimizer.step={step}")
        if actor_step + critic_step < step:
            raise OptimizerConfigError("optimizer.actor_step and optimizer.critic_step cannot account for optimizer.step")
        groups, restored_expert_steps = self._validate_slots(
            tensors, {"actor": actor_step, "critic": critic_step}, training_checkpoint=training_checkpoint,
            check_values=not rollback,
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
        self.actor_step_count = actor_step
        self.critic_step_count = critic_step
        self._expert_steps = restored_expert_steps
        if self._adaptive_kl is not None:
            _, min_lr, max_lr, _, _, _, _, _ = self._adaptive_kl
            saved_lr = tensors.get("optimizer.adaptive_lr")
            if saved_lr is not None:
                if saved_lr.ndim != 0 or not saved_lr.is_floating_point():
                    raise OptimizerConfigError("Expected optimizer.adaptive_lr to be a scalar floating tensor")
                val = float(saved_lr.item())
                if not isfinite(val) or val <= 0:
                    raise OptimizerConfigError(f"Invalid optimizer.adaptive_lr={val}")
                self._adaptive_lr = min(max_lr, max(min_lr, val))
            else:
                self._adaptive_lr = self._base_lr
            saved_ema = tensors.get("optimizer.adaptive_kl_ema")
            if saved_ema is not None:
                if saved_ema.ndim != 0 or not saved_ema.is_floating_point():
                    raise OptimizerConfigError("Expected optimizer.adaptive_kl_ema to be a scalar floating tensor")
                ema_val = float(saved_ema.item())
                if not isfinite(ema_val) or ema_val < 0:
                    raise OptimizerConfigError(f"Invalid optimizer.adaptive_kl_ema={ema_val}")
                self._adaptive_kl_ema = ema_val
            else:
                self._adaptive_kl_ema = None
            for key, attr in (
                ("optimizer.adaptive_kl_cooldown", "_adaptive_kl_cooldown"),
                ("optimizer.adaptive_kl_low_streak", "_adaptive_kl_low_streak"),
            ):
                saved_int = tensors.get(key)
                if saved_int is not None:
                    if saved_int.ndim != 0 or saved_int.dtype != torch.int64:
                        raise OptimizerConfigError(f"Expected {key} to be a scalar int64 tensor")
                    iv = int(saved_int.item())
                    if iv < 0:
                        raise OptimizerConfigError(f"Invalid {key}={iv}")
                    setattr(self, attr, iv)
                else:
                    setattr(self, attr, 0)
        for target, param, slots in groups:
            if isinstance(target, dict):
                target[param] = slots
            else:
                target.state[param] = slots
        self._apply_rates(actor_step, critic_step)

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
    adaptive_kl: tuple[float, float, float, float, float, float, int, int] | None = None
    if cfg.learning_rate_schedule == "adaptive_kl":
        assert cfg.adaptive_kl_target is not None
        assert cfg.adaptive_kl_min_learning_rate is not None
        assert cfg.adaptive_kl_max_learning_rate is not None
        assert cfg.adaptive_kl_factor is not None
        assert cfg.adaptive_kl_ema_decay is not None
        assert cfg.adaptive_kl_increase_factor is not None
        assert cfg.adaptive_kl_cooldown_rounds is not None
        assert cfg.adaptive_kl_increase_patience is not None
        adaptive_kl = (
            cfg.adaptive_kl_target,
            cfg.adaptive_kl_min_learning_rate,
            cfg.adaptive_kl_max_learning_rate,
            cfg.adaptive_kl_factor,
            cfg.adaptive_kl_ema_decay,
            cfg.adaptive_kl_increase_factor,
            cfg.adaptive_kl_cooldown_rounds,
            cfg.adaptive_kl_increase_patience,
        )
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
        critic_base_lr=cfg.critic_learning_rate,
        adaptive_kl=adaptive_kl,
    )


def optimizer_learning_rates(optimizer: MoonlightOptimizer | Optimizer) -> JSONObject:
    """Read the effective rates stored with the latest optimizer update."""
    if isinstance(optimizer, MoonlightOptimizer):
        rates: JSONObject = {"learning_rate": optimizer.learning_rate, "adamw_learning_rate": optimizer.learning_rate}
        if optimizer._critic_params:
            rates["critic_learning_rate"] = optimizer.critic_learning_rate
        return rates
    return {"learning_rate": float(optimizer.param_groups[0]["lr"])}
