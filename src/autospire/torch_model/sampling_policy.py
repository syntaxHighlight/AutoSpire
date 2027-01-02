"""V8 public sampling policy: StructuredTokenEncoder + Dense/Char-MoE Transformer + Dense [B, K_max] ActionHead."""

from __future__ import annotations

import os
from collections import Counter
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Literal, Self

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

from autospire.config import (
    DEFAULT_NONCOMBAT_MAP_DEPTH,
    CharacterExpertsConfig,
    ModelConfig,
    normalize_character_name,
    parse_scene_schedule,
    scene_feed_forward_width,
)
from autospire.json_types import JSONObject
from autospire.recipes import DecisionRecipes, RecipeError
from autospire.representation.packing import (
    PackedV8Batch,
    pack_slab,
    pack_v8_decisions,
    prepare_decision,
)
from autospire.representation.recipe_steps import PreparedRecipeDecision
from autospire.representation.scene_layout import SceneEncoding, SceneLayout
from autospire.representation.scene_schema import OPERATIONS, ROLES, validate_symbols
from kernels.torch_device import DeviceColumns, pack_indices_to_device, to_device
from kernels.torch_scene_attention import PackedSceneAttention, prepare_readout_attention

from .action_head import (
    ActionHead,
    RecipePolicyDecision,
    draw_key,
    sample_dense_decisions,
    uniform_from_key,
)
from .frozen_weights import (
    clear_compute_weights,
    clear_training_weights,
    frozen_compute_weights,
    publish_compute_weights,
    refresh_training_weights,
)
from .layers import PackedReadout, TransformerStack
from .token_encoder import StructuredTokenEncoder

__all__ = [
    "SamplingPolicy",
    "V8DeviceBatch",
    "active_parameter_numel",
    "bind_v8_batch",
    "draw_key",
    "uniform_from_key",
    "v8_slab_columns",
]

_TRAINING_ONLY_PREFIXES = ("critic.",)


def active_parameter_numel(name: str, param: torch.Tensor) -> int:
    """Count one selected row or expert per routed parameter for a single decision."""
    if (
        ".character_experts." in name
        or name in (
            "entities.scene_summary_embed.weight",
            "action_head.scene_embed.weight",
            "action_head.group_pool_w",
            "action_head.scorer_out_w",
            "action_head.scorer_out_b",
            "action_head.group_scorer_out_w",
            "action_head.group_scorer_out_b",
        )
    ):
        return param.numel() // param.shape[0]
    return param.numel()


def _is_training_only_weight_key(name: str) -> bool:
    return name.startswith(_TRAINING_ONLY_PREFIXES)


@dataclass(frozen=True, slots=True, eq=False)
class _ProximalReadoutPlan:
    """Sparse last-layer readout plan for frozen proximal ν evaluation (summaries + referenced entities only)."""

    rows: NDArray[np.int32]
    query_starts: tuple[int, ...]
    readout_character_slices: tuple[tuple[str, int, int], ...]
    summary_indices: NDArray[np.int32]
    action_refs: NDArray[np.int32]


def _build_proximal_readout_plan(
    packed: PackedV8Batch,
    *,
    has_character_experts: bool,
    force: bool = False,
) -> _ProximalReadoutPlan | None:
    total_tokens = packed.token_starts[-1] if packed.token_starts else 0
    if total_tokens <= 0 or packed.policy_count <= 0:
        return None
    valid_refs = packed.action_refs[packed.action_refs >= 0]
    if valid_refs.size:
        all_ids = np.concatenate((packed.summary_indices.reshape(-1), valid_refs))
    else:
        all_ids = packed.summary_indices.reshape(-1)
    rows = np.unique(all_ids).astype(np.int32, copy=False)
    if rows.size == 0 or (not force and rows.size >= (total_tokens * 85) // 100):
        return None
    token_starts_arr = np.asarray(packed.token_starts, dtype=np.int32)
    query_starts = tuple(int(x) for x in np.searchsorted(rows, token_starts_arr, side="left"))
    r_slices: list[tuple[str, int, int]] = []
    if has_character_experts and packed.character_slices:
        for name, start, stop in packed.character_slices:
            r_start = int(np.searchsorted(rows, start, side="left"))
            r_stop = int(np.searchsorted(rows, stop, side="left"))
            if r_stop > r_start:
                r_slices.append((name, r_start, r_stop))
    remapped_summary = np.searchsorted(rows, packed.summary_indices).astype(np.int32, copy=False)
    remapped_refs = packed.action_refs.copy()
    ref_mask = remapped_refs >= 0
    if ref_mask.any():
        remapped_refs[ref_mask] = np.searchsorted(rows, remapped_refs[ref_mask]).astype(np.int32, copy=False)
    return _ProximalReadoutPlan(
        rows=rows,
        query_starts=query_starts,
        readout_character_slices=tuple(r_slices),
        summary_indices=remapped_summary,
        action_refs=remapped_refs,
    )


@dataclass(frozen=True, slots=True, eq=False)
class V8DeviceBatch:
    """Bound device tensors for one V8 rectangular token + action batch."""

    cat_ids: torch.Tensor
    num_ids: torch.Tensor
    num_vals: torch.Tensor
    owner_tags: torch.Tensor
    owner_slots: torch.Tensor
    owner_pos: torch.Tensor
    summary_scene_kinds: torch.Tensor
    action_ops: torch.Tensor | None
    action_groups: torch.Tensor | None
    action_refs: torch.Tensor | None
    action_scalars: torch.Tensor | None
    decision_scene_kinds: torch.Tensor | None
    summary_indices: torch.Tensor | None
    chosen_ordinals: torch.Tensor | None
    action_bucket_order: torch.Tensor | None = None
    action_bucket_inv_order: torch.Tensor | None = None


def v8_slab_columns(
    packed: PackedV8Batch,
) -> tuple[
    tuple[NDArray[Any] | None, ...],
    tuple[NDArray[np.int32] | None, ...],
    tuple[NDArray[Any] | None, ...],
]:
    int64s: list[NDArray[Any] | None] = []
    int32s: list[NDArray[np.int32] | None] = [
        packed.cat_ids,
        packed.num_ids,
        packed.owner_tags,
        packed.owner_slots,
        packed.summary_scene_kinds,
    ]
    floats: list[NDArray[Any] | None] = [
        packed.num_vals,
        packed.owner_pos,
    ]
    if packed.policy_count > 0:
        int32s.extend((
            packed.action_ops,
            packed.action_groups,
            packed.action_refs,
            packed.decision_scene_kinds,
            packed.summary_indices,
        ))
        if packed.chosen_ordinals is not None:
            int64s.append(packed.chosen_ordinals)
        if packed.action_buckets is not None and packed.action_buckets.order is not None:
            int32s.extend((packed.action_buckets.order, packed.action_buckets.inv_order))
        floats.append(packed.action_scalars)
    return tuple(int64s), tuple(int32s), tuple(floats)


def bind_v8_batch(
    packed: PackedV8Batch,
    device: torch.device,
    uploaded: DeviceColumns | None,
) -> V8DeviceBatch:
    if uploaded is not None:
        cat_ids = uploaded[packed.cat_ids].view(packed.cat_ids.shape)
        num_ids = uploaded[packed.num_ids].view(packed.num_ids.shape)
        num_vals = uploaded[packed.num_vals].view(packed.num_vals.shape)
        owner_tags = uploaded[packed.owner_tags].view(packed.owner_tags.shape)
        owner_slots = uploaded[packed.owner_slots].view(packed.owner_slots.shape)
        owner_pos = uploaded[packed.owner_pos].view(packed.owner_pos.shape)
        summary_scene_kinds = uploaded[packed.summary_scene_kinds].view(packed.summary_scene_kinds.shape)
        if packed.policy_count > 0:
            action_ops = uploaded[packed.action_ops].view(packed.action_ops.shape)
            action_groups = uploaded[packed.action_groups].view(packed.action_groups.shape)
            action_refs = uploaded[packed.action_refs].view(packed.action_refs.shape)
            action_scalars = uploaded[packed.action_scalars].view(packed.action_scalars.shape)
            decision_scene_kinds = uploaded[packed.decision_scene_kinds].view(packed.decision_scene_kinds.shape)
            summary_indices = uploaded[packed.summary_indices].view(packed.summary_indices.shape)
            chosen_ordinals = (
                uploaded[packed.chosen_ordinals].view(packed.chosen_ordinals.shape).long()
                if packed.chosen_ordinals is not None
                else None
            )
            if packed.action_buckets is not None and packed.action_buckets.order is not None:
                assert packed.action_buckets.inv_order is not None
                action_bucket_order = uploaded[packed.action_buckets.order].view(packed.action_buckets.order.shape)
                action_bucket_inv_order = uploaded[packed.action_buckets.inv_order].view(
                    packed.action_buckets.inv_order.shape,
                )
            else:
                action_bucket_order = action_bucket_inv_order = None
        else:
            action_ops = action_groups = action_refs = action_scalars = None
            decision_scene_kinds = summary_indices = chosen_ordinals = None
            action_bucket_order = action_bucket_inv_order = None
    else:
        int_cols = [
            packed.cat_ids.reshape(-1),
            packed.num_ids.reshape(-1),
            packed.owner_tags.reshape(-1),
            packed.owner_slots.reshape(-1),
            packed.summary_scene_kinds,
        ]
        if packed.policy_count > 0:
            int_cols.extend((
                packed.action_ops.reshape(-1),
                packed.action_groups.reshape(-1),
                packed.action_refs.reshape(-1),
                packed.decision_scene_kinds,
                packed.summary_indices,
            ))
            if packed.chosen_ordinals is not None:
                int_cols.append(packed.chosen_ordinals)
            if packed.action_buckets is not None and packed.action_buckets.order is not None:
                assert packed.action_buckets.inv_order is not None
                int_cols.extend((packed.action_buckets.order, packed.action_buckets.inv_order))
        dev_ints = pack_indices_to_device(int_cols, device, dtype=torch.int32)
        cat_ids = dev_ints[0].view(packed.cat_ids.shape)
        num_ids = dev_ints[1].view(packed.num_ids.shape)
        owner_tags = dev_ints[2].view(packed.owner_tags.shape)
        owner_slots = dev_ints[3].view(packed.owner_slots.shape)
        summary_scene_kinds = dev_ints[4].view(packed.summary_scene_kinds.shape)
        num_vals = to_device(packed.num_vals.reshape(-1), device, dtype=torch.float32).view(packed.num_vals.shape)
        owner_pos = to_device(packed.owner_pos.reshape(-1), device, dtype=torch.float32).view(packed.owner_pos.shape)
        if packed.policy_count > 0:
            action_ops = dev_ints[5].view(packed.action_ops.shape)
            action_groups = dev_ints[6].view(packed.action_groups.shape)
            action_refs = dev_ints[7].view(packed.action_refs.shape)
            decision_scene_kinds = dev_ints[8].view(packed.decision_scene_kinds.shape)
            summary_indices = dev_ints[9].view(packed.summary_indices.shape)
            cursor = 10
            if packed.chosen_ordinals is not None:
                chosen_ordinals = dev_ints[cursor].view(packed.chosen_ordinals.shape).long()
                cursor += 1
            else:
                chosen_ordinals = None
            if packed.action_buckets is not None and packed.action_buckets.order is not None:
                assert packed.action_buckets.inv_order is not None
                action_bucket_order = dev_ints[cursor].view(packed.action_buckets.order.shape)
                action_bucket_inv_order = dev_ints[cursor + 1].view(packed.action_buckets.inv_order.shape)
            else:
                action_bucket_order = action_bucket_inv_order = None
            action_scalars = to_device(packed.action_scalars.reshape(-1), device, dtype=torch.float32).view(
                packed.action_scalars.shape,
            )
        else:
            action_ops = action_groups = action_refs = action_scalars = None
            decision_scene_kinds = summary_indices = chosen_ordinals = None
            action_bucket_order = action_bucket_inv_order = None

    return V8DeviceBatch(
        cat_ids=cat_ids,
        num_ids=num_ids,
        num_vals=num_vals,
        owner_tags=owner_tags,
        owner_slots=owner_slots,
        owner_pos=owner_pos,
        summary_scene_kinds=summary_scene_kinds,
        action_ops=action_ops,
        action_groups=action_groups,
        action_refs=action_refs,
        action_scalars=action_scalars,
        decision_scene_kinds=decision_scene_kinds,
        summary_indices=summary_indices,
        chosen_ordinals=chosen_ordinals,
        action_bucket_order=action_bucket_order,
        action_bucket_inv_order=action_bucket_inv_order,
    )


class SamplingPolicy(nn.Module):
    """V8 public sampling policy: StructuredTokenEncoder -> TransformerStack -> Dense ActionHead."""

    def __init__(
        self,
        table_size: int,
        width: int,
        *,
        operations: Sequence[str] = OPERATIONS,
        roles: Sequence[str] = ROLES,
        compute_dtype: torch.dtype | str = torch.float32,
        heads: int = 1,
        schedule: str = "A",
        character_experts: CharacterExpertsConfig | None = None,
        noncombat_map_depth: int = DEFAULT_NONCOMBAT_MAP_DEPTH,
        logit_softcap: float | None = None,
        scene_logit_softcaps: Mapping[str, float] | None = None,
        group_logit_softcap: float | None = None,
        numeric_symbol_ids: Sequence[int] | None = None,
    ) -> None:
        super().__init__()
        self.configuration: ModelConfig | None = None
        self.entities = StructuredTokenEncoder(table_size, width, compute_dtype=compute_dtype)
        self._numeric_symbol_set: frozenset[int] = (
            frozenset(int(x) for x in numeric_symbol_ids) if numeric_symbol_ids is not None else frozenset()
        )
        self._operation_ids = validate_symbols(operations)
        self._role_ids = validate_symbols(roles)
        self.noncombat_map_depth = noncombat_map_depth
        self.logit_softcap = logit_softcap
        self._schedule = schedule
        self._scene_logit_softcaps = (
            None if scene_logit_softcaps is None else dict(scene_logit_softcaps)
        )
        self._group_logit_softcap = group_logit_softcap

        actor = parse_scene_schedule(schedule)
        actor_symbols = validate_symbols(tuple(dict.fromkeys(actor)))
        scene_hidden = scene_feed_forward_width(width)
        self._scene_feed_forward_width = scene_hidden
        self._character_experts = character_experts
        if character_experts is not None:
            if not set(character_experts.layers) <= set(actor_symbols):
                raise RecipeError("characterExperts.layers must be a subset of actor scene layers")
            self._character_names = character_experts.characters
            self._character_order = {name: i for i, name in enumerate(self._character_names)}
            self._character_by_normalized = {
                normalize_character_name(name): name for name in self._character_names
            }
            self._expert_block_indices = frozenset(actor_symbols[symbol] for symbol in character_experts.layers)
        else:
            self._character_names = ()
            self._character_order = {}
            self._character_by_normalized = {}
            self._expert_block_indices = frozenset()

        self.action_head = ActionHead(
            width,
            heads,
            num_operations=len(operations),
            logit_softcap=logit_softcap,
            scene_logit_softcaps=scene_logit_softcaps,
            group_logit_softcap=group_logit_softcap,
        )
        self.scene = TransformerStack(
            width,
            heads,
            len(actor_symbols),
            scene_hidden,
            expert_layers=tuple(sorted(self._expert_block_indices)),
            shared_hidden=character_experts.shared_width if character_experts is not None else None,
            expert_hidden=character_experts.expert_width if character_experts is not None else None,
            characters=self._character_names,
        )

        self._actor_order = tuple(actor_symbols[symbol] for symbol in actor)
        self._head_width = width // heads
        self._online_buckets: Counter[str] = Counter()
        self._cache_frozen = False
        self._frozen_cache_valid = False
        self._torch_compiled = False

    def enable_torch_compile(self) -> bool:
        """Compile dense elementwise-heavy CUDA heads (ActionHead + owner-tag tail) with Inductor."""
        if (
            self._torch_compiled
            or self.device.type != "cuda"
            or os.environ.get("AUTOSPIRE_TORCH_COMPILE", "1") == "0"
        ):
            return self._torch_compiled
        # Raise Dynamo recompile limit and use distinct wrapper code objects for train vs eval
        # so multi-g_max ActionHead buckets never collide on dispatch keys or fall back to eager.
        if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "config"):
            cfg = torch._dynamo.config
            if getattr(cfg, "recompile_limit", 32) < 32:
                cfg.recompile_limit = 32  # ty: ignore[invalid-assignment] -- PyTorch stub types recompile_limit as Literal[8]
        raw_score_dense = self.action_head.score_dense

        def _score_dense_eval(context: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
            return raw_score_dense(context, *args, **kwargs)

        def _score_dense_train(context: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
            return raw_score_dense(context, *args, **kwargs)

        compiled_eval = torch.compile(_score_dense_eval, dynamic=True)
        compiled_train = torch.compile(_score_dense_train, dynamic=True)

        def _dispatch_score_dense(context: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
            if torch.is_grad_enabled() and context.requires_grad:
                return compiled_train(context, *args, **kwargs)
            return compiled_eval(context, *args, **kwargs)

        self.action_head.score_dense = _dispatch_score_dense  # type: ignore[method-assign]
        self.entities._owner_tag_tail = torch.compile(self.entities._owner_tag_tail, dynamic=True)  # type: ignore[method-assign]
        self._torch_compiled = True
        return True

    @property
    def scene_encoder(self) -> StructuredTokenEncoder:
        """Unified V8 token & owner-tag encoder (exposes owner_tag_perm management)."""
        return self.entities

    @property
    def device(self) -> torch.device:
        return self.entities.embedding.weight.device

    @property
    def compute_dtype(self) -> torch.dtype:
        return self.entities.compute_dtype

    @property
    def has_character_experts(self) -> bool:
        return self._character_experts is not None

    @property
    def _entity_offset(self) -> int:
        return 1

    def active_parameter_count(self) -> int:
        return sum(
            active_parameter_numel(name, param)
            for name, param in self.named_parameters()
            if param.requires_grad
        )

    def resolve_character(self, character: str | None) -> str:
        if character is None:
            raise RecipeError("Character expert policy requires a character identity")
        canonical = self._character_by_normalized.get(character)
        if canonical is None:
            canonical = self._character_by_normalized.get(normalize_character_name(character))
        if canonical is None:
            raise RecipeError(f"Unknown character for character experts: {character}")
        return canonical

    def enable_frozen_cache(self) -> None:
        self._cache_frozen = True
        self.publish_compute_weights("all")

    def disable_frozen_cache(self) -> None:
        self._cache_frozen = False
        self.clear_compute_weights("all", release=False)

    def make_public_snapshot(self) -> SamplingPolicy:
        """Create an isolated public-only SamplingPolicy mirror for frozen proximal ν evaluation."""
        from .actor_graph import install_actor_weights

        snapshot = SamplingPolicy(
            self.entities.embedding.num_embeddings,
            self.entities.embedding.embedding_dim,
            operations=tuple(self._operation_ids.keys()),
            roles=tuple(self._role_ids.keys()),
            compute_dtype=self.entities.compute_dtype,
            heads=self.scene.blocks[0].self_attention.num_heads,
            schedule=self._schedule,
            character_experts=self._character_experts,
            noncombat_map_depth=self.noncombat_map_depth,
            logit_softcap=self.logit_softcap,
            scene_logit_softcaps=self._scene_logit_softcaps,
            group_logit_softcap=self._group_logit_softcap,
            numeric_symbol_ids=tuple(self._numeric_symbol_set),
        ).to(self.device)
        snapshot.configuration = self.configuration
        snapshot.enable_frozen_cache()
        if self._torch_compiled:
            snapshot.enable_torch_compile()
        install_actor_weights(snapshot, self)
        return snapshot

    @torch.no_grad()
    def proximal_batch_log_probs(
        self,
        packed: PackedV8Batch,
        *,
        attention: PackedSceneAttention | None = None,
        uploaded: DeviceColumns | None = None,
        policy_inv_order: tuple[int, ...] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Evaluate frozen public log-probabilities on an already-packed V8 training batch."""
        device = self.device
        if packed.policy_count <= 0:
            empty = torch.empty(0, dtype=torch.float32, device=device)
            return empty, None
        dev = bind_v8_batch(packed, device, uploaded)
        assert (
            dev.action_ops is not None
            and dev.action_groups is not None
            and dev.action_refs is not None
            and dev.action_scalars is not None
            and dev.decision_scene_kinds is not None
            and dev.summary_indices is not None
            and dev.chosen_ordinals is not None
        )
        sparse_mode = os.environ.get("AUTOSPIRE_PROXIMAL_SPARSE_READOUT", "1").strip().lower()
        readout: PackedReadout | None = None
        readout_char_slices: tuple[tuple[str, int, int], ...] | None = None
        summary_indices = dev.summary_indices
        action_refs = dev.action_refs
        if sparse_mode != "0" and len(self._actor_order) >= 2:
            plan = _build_proximal_readout_plan(
                packed,
                has_character_experts=self.has_character_experts,
                force=(sparse_mode == "force"),
            )
            if plan is not None:
                rows_i32, summary_dev, refs_dev = pack_indices_to_device(
                    (plan.rows, plan.summary_indices.reshape(-1), plan.action_refs.reshape(-1)),
                    device,
                    dtype=torch.int32,
                )
                readout_attn = prepare_readout_attention(
                    packed.token_starts, plan.query_starts, device=device,
                )()
                readout = PackedReadout(rows_i32.long(), readout_attn)
                readout_char_slices = plan.readout_character_slices if self.has_character_experts else None
                summary_indices = summary_dev.view(plan.summary_indices.shape)
                action_refs = refs_dev.view(plan.action_refs.shape)
        context = self._forward_v8_backbone(
            dev,
            packed.token_starts,
            packed.character_slices,
            attention=attention,
            online=False,
            normalize=True,
            readout=readout,
            readout_character_slices=readout_char_slices,
        )
        scores = self.action_head.score_dense_bucketed(
            context,
            action_ops=dev.action_ops,
            action_groups=dev.action_groups,
            action_refs=action_refs,
            action_scalars=dev.action_scalars,
            decision_scene_kinds=dev.decision_scene_kinds,
            summary_indices=summary_indices,
            compute_dtype=self.entities.compute_dtype,
            bucket_plan=packed.action_buckets,
            bucket_order=dev.action_bucket_order,
            bucket_inv_order=dev.action_bucket_inv_order,
            compute_entropy=False,
            compute_tail_barrier=False,
        )
        # Keep full-action log ν in FP32 — BF16 rounding introduces ~0.0035 KL bias even at ν == π.
        all_log_probs = scores.log_probs.detach().to(dtype=torch.float32)
        selected_lp = all_log_probs.gather(1, dev.chosen_ordinals[:, None]).squeeze(1)
        if policy_inv_order is not None:
            inv_idx = torch.tensor(policy_inv_order, dtype=torch.long, device=device)
            selected_lp = selected_lp.index_select(0, inv_idx)
            all_log_probs = all_log_probs.index_select(0, inv_idx)
        return selected_lp, all_log_probs

    @contextmanager
    def frozen_weights(self) -> Generator[None]:
        with torch.no_grad():
            if self._frozen_cache_valid:
                yield
                return
            with frozen_compute_weights(self, self.entities.compute_dtype):
                self._frozen_cache_valid = True
                try:
                    yield
                finally:
                    self._frozen_cache_valid = False

    def publish_compute_weights(
        self, scope: Literal["all", "training"] = "all", *, check_versions: bool = False,
    ) -> None:
        if scope == "training":
            refresh_training_weights(self, self.entities.compute_dtype)
            return
        publish_compute_weights(self, self.entities.compute_dtype, check_versions=check_versions)
        self._frozen_cache_valid = True

    def clear_compute_weights(
        self, scope: Literal["all", "training"] = "all", *, release: bool = False,
    ) -> None:
        if scope == "training":
            clear_training_weights(self, release=release)
            return
        self._frozen_cache_valid = False
        clear_compute_weights(self, release=release)
        if release:
            self.scene.clear_cuda_graphs()

    def refresh_training_weights(self) -> None:
        self.publish_compute_weights("training")

    def _apply(self, fn: Any, recurse: bool = True) -> Self:
        result = super()._apply(fn, recurse=recurse)
        self.clear_compute_weights("all", release=True)
        if self._cache_frozen:
            self.publish_compute_weights("all")
        return result

    def load_weights(
        self, weights: Mapping[str, torch.Tensor] | Sequence[tuple[str, torch.Tensor]], *, strict: bool = True,
    ) -> Self:
        target_device = self.device
        items = weights.items() if isinstance(weights, Mapping) else weights
        state = {
            name: tensor.to(device=target_device)
            for name, tensor in items
            if not _is_training_only_weight_key(name)
        }
        self.load_state_dict(state, strict=strict)
        if self._cache_frozen:
            self.publish_compute_weights("all")
        else:
            self.clear_compute_weights("all", release=False)
        return self

    def scene_compile_metrics(self) -> JSONObject:
        return {
            "online_input_buckets": dict(self._online_buckets),
            "cuda_graph_cumulative": dict(self.scene.cuda_graph_stats()),
        }

    def prepare_decision(
        self, decision: DecisionRecipes, *, layout: SceneLayout | None = None, encoding: SceneEncoding | None = None,
        character: str | None = None,
    ) -> PreparedRecipeDecision:
        resolved_character = self.resolve_character(character) if self.has_character_experts else character
        return prepare_decision(
            decision, operation_ids=self._operation_ids, role_ids=self._role_ids,
            layout=layout, encoding=encoding, noncombat_map_depth=self.noncombat_map_depth,
            character=resolved_character,
        )

    def _forward_v8_backbone(
        self,
        dev: V8DeviceBatch,
        token_starts: tuple[int, ...],
        character_slices: tuple[tuple[str, int, int], ...],
        *,
        attention: PackedSceneAttention | None = None,
        online: bool = False,
        normalize: bool = True,
        readout: PackedReadout | None = None,
        readout_character_slices: Sequence[tuple[str, int, int]] | None = None,
    ) -> torch.Tensor:
        tokens = self.entities(
            dev.cat_ids,
            dev.num_ids,
            dev.num_vals,
            dev.owner_tags,
            dev.owner_slots,
            dev.owner_pos,
            dev.summary_scene_kinds,
        )
        if online:
            self._online_buckets[f"rows={len(tokens)},segments={len(token_starts) - 1}"] += 1
        compute_dtype = self.entities.compute_dtype
        character = (
            character_slices[0][0]
            if self.has_character_experts and len(character_slices) == 1
            else None
        )
        char_slices = character_slices if self.has_character_experts else None
        layout = attention or PackedSceneAttention.for_layout(
            token_starts, head_width=self._head_width, dtype=compute_dtype, device=self.device,
        )
        return self.scene.packed(
            tokens,
            layout.bind(),
            compute_dtype=compute_dtype,
            normalize=normalize,
            layer_order=self._actor_order,
            readout=readout,
            character=character,
            character_slices=char_slices,
            readout_character_slices=readout_character_slices,
        )

    def decisions(
        self,
        prepared: Sequence[PreparedRecipeDecision],
        *,
        online: bool = True,
    ) -> tuple[RecipePolicyDecision, ...]:
        if not prepared:
            return ()
        characters = [self.resolve_character(item.character) for item in prepared] if self.has_character_experts else None
        packed, order = pack_v8_decisions(
            prepared,
            [True] * len(prepared),
            characters=characters,
            character_order=self._character_order or None,
            noncombat_map_depth=self.noncombat_map_depth,
            numeric_symbol_set=self._numeric_symbol_set,
        )
        ints, i32s, floats = v8_slab_columns(packed)
        slab = pack_slab(self.device, ints, floats, int32s=i32s)
        uploaded = None if slab is None else slab.transfer.bind(self.device)
        dev = bind_v8_batch(packed, self.device, uploaded)
        context = self._forward_v8_backbone(
            dev, packed.token_starts, packed.character_slices, online=online, normalize=True,
        )
        assert (
            dev.action_ops is not None
            and dev.action_groups is not None
            and dev.action_refs is not None
            and dev.action_scalars is not None
            and dev.decision_scene_kinds is not None
            and dev.summary_indices is not None
        )
        scores = self.action_head.score_dense(
            context,
            action_ops=dev.action_ops,
            action_groups=dev.action_groups,
            action_refs=dev.action_refs,
            action_scalars=dev.action_scalars,
            decision_scene_kinds=dev.decision_scene_kinds,
            summary_indices=dev.summary_indices,
            compute_dtype=self.entities.compute_dtype,
            compute_entropy=False,
        )
        inv = [0] * len(order)
        for packed_i, orig_i in enumerate(order):
            inv[orig_i] = packed_i
        out: list[RecipePolicyDecision] = []
        for orig_i, item in enumerate(prepared):
            pi = inv[orig_i]
            out_start, out_stop = packed.output_spans[pi]
            k_cnt = int((packed.action_groups[pi] >= 0).sum())
            out.append(RecipePolicyDecision(
                scores.log_probs[pi],
                k_cnt,
                item,
                context,
                out_start,
                out_stop,
                None,
                orig_i,
            ))
        return tuple(out)

    def sample_roots_arrays(
        self,
        states: Sequence[RecipePolicyDecision],
        keys: Sequence[int],
        *,
        greedy: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Vectorized batch-width-invariant root sampling using unified FP64 CDF."""
        n = len(states)
        if n != len(keys):
            raise ValueError("Expected one RNG key per decision state")
        if n == 0:
            return (
                torch.zeros((0,), dtype=torch.int64, device=self.device),
                torch.zeros((0,), dtype=torch.float32, device=self.device),
            )
        k_max = max(state._action_count for state in states)
        padded = torch.full((n, k_max), -float("inf"), dtype=torch.float32, device=self.device)
        for i, state in enumerate(states):
            k = state._action_count
            if k > 0:
                padded[i, :k] = state._log_probs[:k]
        return sample_dense_decisions(padded, keys, greedy=greedy, uniform_fn=uniform_from_key)
