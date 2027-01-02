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
from autospire.representation.packing import pack_slab
from autospire.representation.recipe_steps import PreparedRecipeDecision
from autospire.representation.scene_layout import SceneEncoding, SceneLayout
from autospire.representation.scene_schema import OPERATIONS, ROLES, validate_symbols
from autospire.representation.v8_packing import PackedV8Batch, pack_v8_decisions, prepare_decision
from kernels.dispatch import fused_owner_tag_tail_flag
from kernels.torch_device import DeviceColumns, pack_indices_to_device, to_device
from kernels.torch_scene_attention import PackedSceneAttention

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
from .layers import TransformerStack
from .token_encoder import StructuredTokenEncoder

__all__ = [
    "PolicyArchitectureSpec",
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


@dataclass(frozen=True, slots=True)
class PolicyArchitectureSpec:
    """Single source of truth for SamplingPolicy, RecipePolicy, and public snapshot construction."""

    table_size: int
    width: int
    operations: tuple[str, ...] = OPERATIONS
    roles: tuple[str, ...] = ROLES
    compute_dtype: torch.dtype | str = torch.float32
    heads: int = 1
    schedule: str = "A"
    character_experts: CharacterExpertsConfig | None = None
    noncombat_map_depth: int = DEFAULT_NONCOMBAT_MAP_DEPTH
    logit_softcap: float | None = None
    scene_logit_softcaps: Mapping[str, float] | None = None
    group_logit_softcap: float | None = None
    numeric_symbol_ids: tuple[int, ...] = ()

    @classmethod
    def from_config(
        cls,
        table_size: int,
        config: ModelConfig,
        *,
        operations: Sequence[str] = OPERATIONS,
        roles: Sequence[str] = ROLES,
        numeric_symbol_ids: Sequence[int] | None = None,
    ) -> PolicyArchitectureSpec:
        return cls(
            table_size=table_size,
            width=config.width,
            operations=tuple(operations),
            roles=tuple(roles),
            compute_dtype=config.precision,
            heads=config.heads,
            schedule=config.scene_schedule,
            character_experts=config.character_experts,
            noncombat_map_depth=config.noncombat_map_depth,
            logit_softcap=config.logit_softcap,
            scene_logit_softcaps=(
                None if config.scene_logit_softcaps is None else dict(config.scene_logit_softcaps)
            ),
            group_logit_softcap=config.group_logit_softcap,
            numeric_symbol_ids=() if numeric_symbol_ids is None else tuple(int(x) for x in numeric_symbol_ids),
        )


@dataclass(frozen=True, slots=True, eq=False)
class _ScoredV8Actions:
    selected_log_probs: torch.Tensor
    all_log_probs: torch.Tensor
    entropy: torch.Tensor
    choice_counts: torch.Tensor
    tail_barrier: torch.Tensor | None = None
    raw_max_gap: torch.Tensor | None = None
    softcap_sat: torch.Tensor | None = None
    dead_option: torch.Tensor | None = None
    strat_multi_mask: torch.Tensor | None = None
    fork_log_probs: torch.Tensor | None = None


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
    fork_ordinals: torch.Tensor | None = None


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
        if packed.fork_ordinals is not None:
            int32s.append(packed.fork_ordinals)
        floats.append(packed.action_scalars)
    return tuple(int64s), tuple(int32s), tuple(floats)


def bind_v8_batch(
    packed: PackedV8Batch,
    device: torch.device,
    uploaded: DeviceColumns | None,
) -> V8DeviceBatch:
    if uploaded is not None:
        def fetch_int(arr: NDArray[Any]) -> torch.Tensor:
            return uploaded[arr].view(arr.shape)

        def fetch_float(arr: NDArray[Any]) -> torch.Tensor:
            return uploaded[arr].view(arr.shape)
    else:
        int_sources: list[NDArray[Any]] = [
            packed.cat_ids,
            packed.num_ids,
            packed.owner_tags,
            packed.owner_slots,
            packed.summary_scene_kinds,
        ]
        if packed.policy_count > 0:
            int_sources.extend((
                packed.action_ops,
                packed.action_groups,
                packed.action_refs,
                packed.decision_scene_kinds,
                packed.summary_indices,
            ))
            if packed.chosen_ordinals is not None:
                int_sources.append(packed.chosen_ordinals)
            if packed.action_buckets is not None and packed.action_buckets.order is not None:
                assert packed.action_buckets.inv_order is not None
                int_sources.extend((packed.action_buckets.order, packed.action_buckets.inv_order))
            if packed.fork_ordinals is not None:
                int_sources.append(packed.fork_ordinals)
        dev_ints = pack_indices_to_device([arr.reshape(-1) for arr in int_sources], device, dtype=torch.int32)
        int_map = {id(arr): tensor for arr, tensor in zip(int_sources, dev_ints, strict=True)}

        def fetch_int(arr: NDArray[Any]) -> torch.Tensor:
            return int_map[id(arr)].view(arr.shape)

        def fetch_float(arr: NDArray[Any]) -> torch.Tensor:
            return to_device(arr.reshape(-1), device, dtype=torch.float32).view(arr.shape)

    action_ops = action_groups = action_refs = action_scalars = None
    decision_scene_kinds = summary_indices = chosen_ordinals = None
    action_bucket_order = action_bucket_inv_order = fork_ordinals = None
    if packed.policy_count > 0:
        action_ops = fetch_int(packed.action_ops)
        action_groups = fetch_int(packed.action_groups)
        action_refs = fetch_int(packed.action_refs)
        action_scalars = fetch_float(packed.action_scalars)
        decision_scene_kinds = fetch_int(packed.decision_scene_kinds)
        summary_indices = fetch_int(packed.summary_indices)
        if packed.chosen_ordinals is not None:
            chosen_ordinals = fetch_int(packed.chosen_ordinals).long()
        if packed.action_buckets is not None and packed.action_buckets.order is not None:
            assert packed.action_buckets.inv_order is not None
            action_bucket_order = fetch_int(packed.action_buckets.order)
            action_bucket_inv_order = fetch_int(packed.action_buckets.inv_order)
        if packed.fork_ordinals is not None:
            fork_ordinals = fetch_int(packed.fork_ordinals)

    return V8DeviceBatch(
        cat_ids=fetch_int(packed.cat_ids),
        num_ids=fetch_int(packed.num_ids),
        num_vals=fetch_float(packed.num_vals),
        owner_tags=fetch_int(packed.owner_tags),
        owner_slots=fetch_int(packed.owner_slots),
        owner_pos=fetch_float(packed.owner_pos),
        summary_scene_kinds=fetch_int(packed.summary_scene_kinds),
        action_ops=action_ops,
        action_groups=action_groups,
        action_refs=action_refs,
        action_scalars=action_scalars,
        decision_scene_kinds=decision_scene_kinds,
        summary_indices=summary_indices,
        chosen_ordinals=chosen_ordinals,
        action_bucket_order=action_bucket_order,
        action_bucket_inv_order=action_bucket_inv_order,
        fork_ordinals=fork_ordinals,
    )


class SamplingPolicy(nn.Module):
    """V8 public sampling policy: StructuredTokenEncoder -> TransformerStack -> Dense ActionHead."""

    def __init__(
        self,
        table_size: int = 0,
        width: int = 0,
        *,
        spec: PolicyArchitectureSpec | None = None,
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
        if spec is None:
            spec = PolicyArchitectureSpec(
                table_size=table_size,
                width=width,
                operations=tuple(operations),
                roles=tuple(roles),
                compute_dtype=compute_dtype,
                heads=heads,
                schedule=schedule,
                character_experts=character_experts,
                noncombat_map_depth=noncombat_map_depth,
                logit_softcap=logit_softcap,
                scene_logit_softcaps=None if scene_logit_softcaps is None else dict(scene_logit_softcaps),
                group_logit_softcap=group_logit_softcap,
                numeric_symbol_ids=() if numeric_symbol_ids is None else tuple(int(x) for x in numeric_symbol_ids),
            )
        self.configuration: ModelConfig | None = None
        self.entities = StructuredTokenEncoder(spec.table_size, spec.width, compute_dtype=spec.compute_dtype)
        self._spec = PolicyArchitectureSpec(
            table_size=spec.table_size,
            width=spec.width,
            operations=spec.operations,
            roles=spec.roles,
            compute_dtype=self.entities.compute_dtype,
            heads=spec.heads,
            schedule=spec.schedule,
            character_experts=spec.character_experts,
            noncombat_map_depth=spec.noncombat_map_depth,
            logit_softcap=spec.logit_softcap,
            scene_logit_softcaps=(
                None if spec.scene_logit_softcaps is None else dict(spec.scene_logit_softcaps)
            ),
            group_logit_softcap=spec.group_logit_softcap,
            numeric_symbol_ids=spec.numeric_symbol_ids,
        )
        self._numeric_symbol_set: frozenset[int] = frozenset(spec.numeric_symbol_ids)
        self._operation_ids = validate_symbols(spec.operations)
        self._role_ids = validate_symbols(spec.roles)
        self.noncombat_map_depth = spec.noncombat_map_depth
        self.logit_softcap = spec.logit_softcap
        self._schedule = spec.schedule
        self._scene_logit_softcaps = (
            None if spec.scene_logit_softcaps is None else dict(spec.scene_logit_softcaps)
        )
        self._group_logit_softcap = spec.group_logit_softcap

        actor = parse_scene_schedule(spec.schedule)
        actor_symbols = validate_symbols(tuple(dict.fromkeys(actor)))
        scene_hidden = scene_feed_forward_width(spec.width)
        self._scene_feed_forward_width = scene_hidden
        self._character_experts = spec.character_experts
        if spec.character_experts is not None:
            if not set(spec.character_experts.layers) <= set(actor_symbols):
                raise RecipeError("characterExperts.layers must be a subset of actor scene layers")
            self._character_names = spec.character_experts.characters
            self._character_order = {name: i for i, name in enumerate(self._character_names)}
            self._character_by_normalized = {
                normalize_character_name(name): name for name in self._character_names
            }
            self._expert_block_indices = frozenset(actor_symbols[symbol] for symbol in spec.character_experts.layers)
        else:
            self._character_names = ()
            self._character_order = {}
            self._character_by_normalized = {}
            self._expert_block_indices = frozenset()

        self.action_head = ActionHead(
            spec.width,
            spec.heads,
            num_operations=len(spec.operations),
            logit_softcap=spec.logit_softcap,
            scene_logit_softcaps=spec.scene_logit_softcaps,
            group_logit_softcap=spec.group_logit_softcap,
        )
        self.scene = TransformerStack(
            spec.width,
            spec.heads,
            len(actor_symbols),
            scene_hidden,
            expert_layers=tuple(sorted(self._expert_block_indices)),
            shared_hidden=spec.character_experts.shared_width if spec.character_experts is not None else None,
            expert_hidden=spec.character_experts.expert_width if spec.character_experts is not None else None,
            characters=self._character_names,
        )

        self._actor_order = tuple(actor_symbols[symbol] for symbol in actor)
        self._head_width = spec.width // spec.heads
        self._online_buckets: Counter[str] = Counter()
        self._cache_frozen = False
        self._frozen_cache_valid = False
        self._torch_compiled = False

    @classmethod
    def from_spec(
        cls,
        spec: PolicyArchitectureSpec,
        *,
        configuration: ModelConfig | None = None,
        device: torch.device | str | None = None,
    ) -> Self:
        model = cls(spec=spec)
        if device is not None:
            model = model.to(device)
        model.configuration = configuration
        return model

    @classmethod
    def from_config(
        cls,
        table_size: int,
        config: ModelConfig,
        *,
        device: torch.device | str | None = None,
        numeric_symbol_ids: Sequence[int] | None = None,
    ) -> Self:
        spec = PolicyArchitectureSpec.from_config(
            table_size, config, numeric_symbol_ids=numeric_symbol_ids,
        )
        return cls.from_spec(spec, configuration=config, device=device)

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
        if not fused_owner_tag_tail_flag():
            self.entities._owner_tag_tail = torch.compile(self.entities._owner_tag_tail, dynamic=True)  # type: ignore[method-assign]
        self._torch_compiled = True
        return True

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

        snapshot = SamplingPolicy.from_spec(
            self._spec, configuration=self.configuration, device=self.device,
        )
        snapshot.enable_frozen_cache()
        if self._torch_compiled:
            snapshot.enable_torch_compile()
        install_actor_weights(snapshot, self)
        return snapshot

    def _score_v8_actions(
        self,
        context: torch.Tensor,
        packed: PackedV8Batch,
        dev: V8DeviceBatch,
        *,
        policy_inv_order: tuple[int, ...] | None = None,
        compute_entropy: bool = False,
        compute_tail_barrier: bool = False,
        tail_uniform_mass: float = 0.02,
        gather_fork: bool = True,
    ) -> _ScoredV8Actions:
        assert (
            dev.action_ops is not None
            and dev.action_groups is not None
            and dev.action_refs is not None
            and dev.action_scalars is not None
            and dev.decision_scene_kinds is not None
            and dev.summary_indices is not None
            and dev.chosen_ordinals is not None
        )
        scores = self.action_head.score_dense_bucketed(
            context,
            action_ops=dev.action_ops,
            action_groups=dev.action_groups,
            action_refs=dev.action_refs,
            action_scalars=dev.action_scalars,
            decision_scene_kinds=dev.decision_scene_kinds,
            summary_indices=dev.summary_indices,
            compute_dtype=self.entities.compute_dtype,
            bucket_plan=packed.action_buckets,
            bucket_order=dev.action_bucket_order,
            bucket_inv_order=dev.action_bucket_inv_order,
            compute_entropy=compute_entropy,
            compute_tail_barrier=compute_tail_barrier,
            tail_uniform_mass=tail_uniform_mass,
        )
        # Keep full-action log-probs in FP32 — BF16 rounding introduces ~0.0035 KL bias even at ν == π.
        logp_f32 = scores.log_probs.to(dtype=torch.float32)
        all_log_probs = logp_f32.detach()
        selected_lp = logp_f32.gather(1, dev.chosen_ordinals[:, None]).squeeze(1)
        fork_log_probs: torch.Tensor | None = None
        if gather_fork and dev.fork_ordinals is not None:
            fork_valid = dev.fork_ordinals >= 0
            safe_fork_ord = dev.fork_ordinals.clamp_min(0).long()
            gathered_fork = logp_f32.gather(1, safe_fork_ord)
            fork_log_probs = torch.where(fork_valid, gathered_fork, gathered_fork.new_zeros(()))
        if compute_entropy:
            assert scores.entropies is not None
            entropy = scores.entropies
        else:
            entropy = torch.empty(0, dtype=torch.float32, device=context.device)
        choice_counts = scores.choice_counts
        tail_barrier = scores.tail_barrier
        raw_max_gap = scores.raw_max_gap
        softcap_sat = scores.softcap_sat
        dead_option = scores.dead_option
        strat_multi_mask = scores.strat_multi_mask

        if policy_inv_order is not None:
            inv_idx = torch.tensor(policy_inv_order, dtype=torch.long, device=context.device)
            selected_lp = selected_lp.index_select(0, inv_idx)
            all_log_probs = all_log_probs.index_select(0, inv_idx)
            if fork_log_probs is not None:
                fork_log_probs = fork_log_probs.index_select(0, inv_idx)
            if compute_entropy:
                entropy = entropy.index_select(0, inv_idx)
            choice_counts = choice_counts.index_select(0, inv_idx)
            if tail_barrier is not None:
                tail_barrier = tail_barrier.index_select(0, inv_idx)
            if raw_max_gap is not None:
                raw_max_gap = raw_max_gap.index_select(0, inv_idx)
            if softcap_sat is not None:
                softcap_sat = softcap_sat.index_select(0, inv_idx)
            if dead_option is not None:
                dead_option = dead_option.index_select(0, inv_idx)
            if strat_multi_mask is not None:
                strat_multi_mask = strat_multi_mask.index_select(0, inv_idx)

        return _ScoredV8Actions(
            selected_log_probs=selected_lp,
            all_log_probs=all_log_probs,
            entropy=entropy,
            choice_counts=choice_counts,
            tail_barrier=tail_barrier,
            raw_max_gap=raw_max_gap,
            softcap_sat=softcap_sat,
            dead_option=dead_option,
            strat_multi_mask=strat_multi_mask,
            fork_log_probs=fork_log_probs,
        )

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
        context = self._forward_v8_backbone(
            dev, packed.token_starts, packed.character_slices, attention=attention, online=False, normalize=True,
        )
        scored = self._score_v8_actions(
            context, packed, dev, policy_inv_order=policy_inv_order, gather_fork=False,
        )
        return scored.selected_log_probs, scored.all_log_probs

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
            character=character,
            character_slices=char_slices,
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
        transfer = pack_slab(self.device, ints, floats, int32s=i32s)
        uploaded = None if transfer is None else transfer.bind(self.device)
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
