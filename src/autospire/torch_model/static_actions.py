"""Fixed-capacity root routes for a full Actor CUDA graph."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import torch
from numpy.typing import NDArray

from autospire.engine.native_ext import load_native_extension
from autospire.engine.native_routes import compact_actions
from autospire.recipes import RecipeError

from .layers import policy_linear

if TYPE_CHECKING:
    from autospire.representation.recipe_steps import PreparedRecipeDecision

    from .recipe_policy import PreparedRootBatch, RecipePolicy

DENSE_ACTION_BUCKET = 128


def _sampling_width(batch: int) -> int:
    # A single decision can have more than 128 legal actions. Only the
    # dense graph pads its CDF to the entire action column capacity.
    return batch * 16 if batch == DENSE_ACTION_BUCKET else 64


def static_actions_layout(batch: int) -> tuple[tuple[int, torch.dtype], ...]:
    capacity = batch * 16
    return (
        (capacity * 4, torch.int32),
        (batch * 48 * 3, torch.int32),
        (batch + 1, torch.int32),
        (batch, torch.float32),
    )


def prepare_actions(
    root: PreparedRootBatch, batch: int,
    *, out: tuple[np.ndarray, ...] | None = None,
) -> tuple[np.ndarray, ...] | None:
    """Group each action's operands stably in the same order as _encode_action_routes."""
    plan = root.actions
    assert plan is not None
    routes = plan.routes
    packed = routes.packed
    assert packed is not None
    if out is not None:
        try:
            ext = load_native_extension()
        except FileNotFoundError:
            ext = None
        if ext is not None and packed.dtype == np.int64 and packed.flags.c_contiguous:
            root_starts = np.ascontiguousarray(plan.root_starts, dtype=np.int64)
            root_owners = np.ascontiguousarray(plan.root_owners, dtype=np.int64)
            output_starts = np.ascontiguousarray(plan.output_starts, dtype=np.int64)
            uniforms = np.ascontiguousarray(root.sampling.uniforms, dtype=np.float32)
            kind_sizes = (
                len(routes.row.values), len(routes.preview.values), len(routes.scalar.values),
                len(routes.category.values), len(routes.position.values),
            )
            ok = ext.pack_static_actions_into(
                packed, root_starts, root_owners, output_starts, uniforms,
                kind_sizes, batch, root.sampling.width, _sampling_width(batch),
                out[0], out[1], out[2], out[3],
            )
            return out if ok else None
    count = len(plan.output_starts)
    actions = plan.root_starts[-1]
    operands = (len(packed) - actions) // 3
    capacity = batch * 16
    # One forced dummy action per unused scene keeps every CDF segment nonempty.
    if count > batch or actions + batch - count > capacity or operands > batch * 48 or root.sampling.width > _sampling_width(batch):
        return None
    if operands:
        values, owners, roles = packed[actions:].reshape(3, operands)
        if values.min(initial=0) < -(2**31) or values.max(initial=0) >= 2**31:
            return None
    if out is None:
        pairs = np.zeros((capacity, 4), dtype=np.int32)
        arguments = np.zeros((batch * 48, 3), dtype=np.int32)
        starts = np.empty(batch + 1, dtype=np.int32)
        draws = np.zeros(batch, dtype=np.float32)
    else:
        pairs_flat, arguments_flat, starts, draws = out
        pairs = pairs_flat.reshape(capacity, 4)
        pairs.fill(0)
        arguments = arguments_flat.reshape(batch * 48, 3)
        arguments.fill(0)
        draws.fill(0)
    starts[:count + 1] = plan.root_starts
    starts[count + 1:] = np.arange(actions + 1, actions + 1 + batch - count, dtype=np.int32)
    draws[:count] = root.sampling.uniforms

    pairs[:actions, 0] = routes.operations
    pairs[:actions, 1] = plan.output_starts[plan.root_owners]
    if operands:
        order = np.argsort(owners, stable=True)
        sizes = [len(r.values) for r in (routes.row, routes.preview, routes.scalar, routes.category, routes.position)]
        kinds = np.repeat(np.arange(5, dtype=np.int32), sizes)
        arguments[:operands, 0] = kinds[order]
        arguments[:operands, 1] = roles[order]
        arguments[:operands, 2] = values[order]
        np.cumsum(np.bincount(owners, minlength=actions), out=pairs[:actions, 3])
        pairs[1:actions, 2] = pairs[:actions - 1, 3]
    return pairs.ravel(), arguments.ravel(), starts, draws


def prepare_actions_direct(
    items: Sequence[PreparedRecipeDecision],
    key_starts: Sequence[int],
    output_spans: Sequence[tuple[int, int]],
    entity_offset: int,
    uniforms: NDArray[np.float32],
    sampling_width: int,
    batch: int,
    *,
    out: tuple[np.ndarray, ...] | None = None,
) -> tuple[np.ndarray, ...] | None:
    """Single-pass Rust direct scatter of per-decision ActionRoutes into pinned _Host action views."""
    if out is None:
        return None
    try:
        ext = load_native_extension()
    except FileNotFoundError:
        return None
    direct_items = []
    for item in items:
        buffer = compact_actions(item.actions)
        if buffer is None:
            return None
        direct_items.append(buffer)
    uniforms_f32 = (
        uniforms if uniforms.dtype == np.float32 and uniforms.flags.c_contiguous
        else np.ascontiguousarray(uniforms, dtype=np.float32)
    )
    try:
        ok = ext.pack_static_actions_direct_into(
            direct_items, key_starts, output_spans, entity_offset, uniforms_f32, batch, sampling_width, _sampling_width(batch),
            out[0], out[1], out[2], out[3],
        )
    except ValueError as exc:
        raise RecipeError(str(exc)) from exc
    return out if ok else None


def sample_actions(
    model: RecipePolicy, context: torch.Tensor, keys: torch.Tensor, columns: tuple[torch.Tensor, ...],
) -> torch.Tensor:
    """Use the same FP32 score, segment normalization and strict-CDF draw as eager CUDA."""
    from kernels._triton_actor import decision_log_probs, root_pairs, sample_roots

    pairs, arguments, starts, draws = columns
    inputs = root_pairs(
        context, keys, model.operation_embeddings.weight, model.role_embeddings.weight, model.category_embeddings.weight,
        model.scalar_weight, model.position_weight, pairs, arguments,
    )
    logp = decision_log_probs(
        policy_linear(model.action_scorer_in, inputs), model.action_scorer_out, starts, model.logit_softcap,
    )
    ordinals, selected = sample_roots(logp, draws, starts, _sampling_width(len(draws)))
    return torch.stack((ordinals.float(), selected))
