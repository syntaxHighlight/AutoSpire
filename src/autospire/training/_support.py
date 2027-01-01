"""Shared setup for synchronous online training."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

from autospire.json_types import JSONObject, JSONValue
from autospire.torch_model.critic import CriticOutput
from autospire.torch_model.layers import policy_norm
from autospire.torch_model.sampling_policy import bind_v8_batch
from autospire.training.optimizing import MoonlightOptimizer, make_optimizer
from kernels.actor import use_scene_kernels
from kernels.torch_device import cuda_active, default_device

if TYPE_CHECKING:
    from autospire.torch_model.recipe_policy import PreparedTrainingBatch, RecipePolicy

_MIB = 1024 * 1024
type Emit = Callable[[JSONValue], None]


@dataclass(frozen=True, slots=True)
class PolicyVersion:
    completed_rounds: int
    optimizer_updates: int
    policy_id: str


@dataclass(slots=True)
class FloorStats:
    count: int = 0
    total: int = 0
    maximum: int = 0

    def add(self, floors: int) -> None:
        self.count += 1
        self.total += floors
        self.maximum = max(self.maximum, floors)

    def merge(self, group: FloorStats) -> None:
        self.count += group.count
        self.total += group.total
        self.maximum = max(self.maximum, group.maximum)

    @property
    def mean(self) -> float | None:
        return self.total / self.count if self.count else None

    def to_json(self) -> JSONObject:
        return {
            "mean_floors_reached": self.mean,
            "max_floors_reached": self.maximum if self.count else None,
        }


def materialize() -> None:
    if cuda_active():
        torch.cuda.current_stream().synchronize()


_round_peak_bytes = 0


def memory_active() -> int:
    device = default_device()
    return int(torch.cuda.memory_allocated(device)) if device.type == "cuda" else 0


def memory_cache() -> int:
    device = default_device()
    return int(torch.cuda.memory_reserved(device)) if device.type == "cuda" else 0


def memory_peak() -> int:
    device = default_device()
    if device.type != "cuda":
        return 0
    return max(_round_peak_bytes, int(torch.cuda.max_memory_allocated(device)))


def reset_memory_peak() -> None:
    global _round_peak_bytes
    _round_peak_bytes = 0
    device = default_device()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def sample_memory_peak() -> int:
    """Return current CUDA peak bytes, preserve round-wide peak, and reset peak stats."""
    global _round_peak_bytes
    device = default_device()
    if device.type != "cuda":
        return 0
    peak = int(torch.cuda.max_memory_allocated(device))
    if peak > _round_peak_bytes:
        _round_peak_bytes = peak
    torch.cuda.reset_peak_memory_stats(device)
    return peak


def memory_alloc_retries() -> int:
    device = default_device()
    if device.type != "cuda":
        return 0
    return int(torch.cuda.memory_stats(device).get("num_alloc_retries", 0))


def memory_device_total() -> int:
    device = default_device()
    if device.type != "cuda":
        return 0
    return int(torch.cuda.get_device_properties(device).total_memory)


def memory_device_used() -> int:
    device = default_device()
    if device.type != "cuda":
        return 0
    free, total = torch.cuda.mem_get_info(device)
    return max(0, int(total) - int(free))


def _snapshot_device_group(
    items: Sequence[tuple[str, torch.Tensor]],
) -> list[tuple[str, torch.Tensor]]:
    """Coalesce same-(device, dtype) non-CPU tensors into a single contiguous D2H transfer."""
    if len(items) == 1:
        name, tensor = items[0]
        return [(name, tensor.to(device="cpu", copy=True, memory_format=torch.contiguous_format))]
    flat_dev = torch.cat([tensor.reshape(-1) for _, tensor in items])
    flat_cpu = flat_dev.to(device="cpu", non_blocking=False)
    del flat_dev
    sizes = [tensor.numel() for _, tensor in items]
    return [
        (name, chunk.view_as(tensor))
        for (name, tensor), chunk in zip(items, flat_cpu.split(sizes), strict=True)
    ]


def _cpu_snapshot(views: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Copy directly into storage owned by the writer, coalescing non-CPU D2H by (device, dtype)."""
    if not views:
        return {}
    saved: dict[str, torch.Tensor] = {}
    device_groups: dict[tuple[torch.device, torch.dtype], list[tuple[str, torch.Tensor]]] = {}
    for name, value in views.items():
        detached = value.detach()
        if detached.device.type == "cpu":
            saved[name] = detached.clone(memory_format=torch.contiguous_format)
        else:
            device_groups.setdefault((detached.device, detached.dtype), []).append((name, detached))
    if not device_groups:
        return saved
    for items in device_groups.values():
        for name, cpu_tensor in _snapshot_device_group(items):
            saved[name] = cpu_tensor
    return {name: saved[name] for name in views}


def _training_optimizer_state(model: nn.Module, optimizer: MoonlightOptimizer) -> dict[str, torch.Tensor]:
    del model
    return _cpu_snapshot(optimizer.state_views(training_checkpoint=True))


def _optimizer(
    model: nn.Module, optimizer_configuration: JSONObject, state: Mapping[str, torch.Tensor],
    *, expected_updates: int | None = None,
) -> MoonlightOptimizer:
    optimizer = make_optimizer(model, optimizer_configuration)
    optimizer.load_state_tensors(
        state, expected_updates=expected_updates, training_checkpoint=True,
    )
    return optimizer


def _configure_memory() -> None:
    if cuda_active():
        torch.cuda.empty_cache()


def require_finite_tensors(
    groups: Sequence[tuple[str, Mapping[str, torch.Tensor]]],
    *,
    error_type: type[Exception] = ValueError,
    context: str = "",
) -> None:
    """Verify every floating-point or complex tensor in each named mapping is finite."""
    suffix = f" {context}" if context else ""
    for group_name, tensors in groups:
        for key, tensor in tensors.items():
            if (
                tensor.numel()
                and (tensor.is_floating_point() or tensor.is_complex())
                and not bool(torch.isfinite(tensor).all().item())
            ):
                raise error_type(f"Nonfinite tensor in {group_name} ({key}){suffix}")


@dataclass(frozen=True, slots=True)
class PackedBatchForward:
    log_probs: torch.Tensor
    valid_mask: torch.Tensor
    action_counts: NDArray[np.int64]
    critic_output: CriticOutput | None = None


def forward_packed_batch(
    model: RecipePolicy,
    batch: PreparedTrainingBatch,
) -> PackedBatchForward:
    """Score the full dense `[B, K_max]` legal action distribution and optional detached Critic logits."""
    device = model.device
    assert batch.packed is not None and batch.attention is not None
    packed = batch.packed
    uploaded = (
        batch.uploaded
        if batch.uploaded is not None
        else (None if batch.transfer is None else batch.transfer.bind(device))
    )
    if device.type == "cuda" and torch.is_grad_enabled():
        if model.entities.compute_dtype != torch.bfloat16:
            raise RuntimeError(
                f"CUDA training requires bfloat16 compute precision, got {model.entities.compute_dtype}",
            )
        if not use_scene_kernels(device):
            raise RuntimeError("CUDA training requires fused Triton scene kernels")
        if uploaded is None:
            raise RuntimeError("CUDA training requires a bound ColumnTransfer Pinned Slab")

    dev = bind_v8_batch(packed, device, uploaded)
    packed_output = model._forward_v8_backbone(
        dev, packed.token_starts, packed.character_slices, attention=batch.attention, online=False,
    )
    assert (
        dev.action_ops is not None
        and dev.action_groups is not None
        and dev.action_refs is not None
        and dev.action_scalars is not None
        and dev.decision_scene_kinds is not None
        and dev.summary_indices is not None
    )
    context = policy_norm(model.scene.final_norm, packed_output.float())
    scores = model.action_head.score_dense_bucketed(
        context,
        action_ops=dev.action_ops,
        action_groups=dev.action_groups,
        action_refs=dev.action_refs,
        action_scalars=dev.action_scalars,
        decision_scene_kinds=dev.decision_scene_kinds,
        summary_indices=dev.summary_indices,
        compute_dtype=model.entities.compute_dtype,
        bucket_plan=packed.action_buckets,
        bucket_order=dev.action_bucket_order,
        bucket_inv_order=dev.action_bucket_inv_order,
        compute_entropy=False,
    )
    log_probs = scores.log_probs
    valid_mask = dev.action_groups >= 0
    action_counts = (packed.action_groups >= 0).sum(axis=1, dtype=np.int64)
    if batch.policy_inv_order is not None:
        inv_idx = torch.tensor(batch.policy_inv_order, dtype=torch.long, device=device)
        log_probs = log_probs.index_select(0, inv_idx)
        valid_mask = valid_mask.index_select(0, inv_idx)
        action_counts = action_counts[np.asarray(batch.policy_inv_order, dtype=np.int64)]

    critic_output: CriticOutput | None = None
    if batch.critic is not None:
        critic_inputs = model._bind_critic_inputs(
            batch.critic,
            scores.context,
            pre_normalized=True,
            uploaded=uploaded if batch.critic.transfer is None else None,
            stop_gradient=True,
        )
        critic_output = model._critic_from_prepared(critic_inputs, stop_gradient=True)
    return PackedBatchForward(
        log_probs=log_probs,
        valid_mask=valid_mask,
        action_counts=action_counts,
        critic_output=critic_output,
    )
