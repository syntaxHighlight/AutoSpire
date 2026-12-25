"""Shared scene Transformer, contextual interactive action heads, and thin successor head."""

from __future__ import annotations

from collections import Counter
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from itertools import accumulate, pairwise
from typing import Any, Literal, Self

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

from autospire.config import (
    DEFAULT_CRITIC_TRUNK_GRAD_SCALE,
    DEFAULT_NONCOMBAT_MAP_DEPTH,
    CharacterExpertsConfig,
    CriticConfig,
    ModelConfig,
    normalize_character_name,
    parse_scene_schedule,
    scene_feed_forward_width,
)
from autospire.critic_inputs import CriticInputs
from autospire.engine import packing as native_slab
from autospire.json_types import JSONObject
from autospire.recipes import DecisionRecipes, RecipeError
from autospire.representation.packing import (
    PackedActionBatch,
    PackedScenePlan,
    PreparedRecipeBatch,
    concat_prepared_recipe_batches,
    pack_decision_actions,
    plan_critic_anchors,
    plan_scene_gather,
    prepare_decision,
)
from autospire.representation.planning import PlanningCounts, RecipeDecisionWork, decision_columns
from autospire.representation.recipe_steps import (
    ActionRoutes,
    PreparedRecipeDecision,
    RecipeStep,
    RecipeTargets,
    forced_recipe_action,
)
from autospire.representation.scene_layout import SceneEncoding, SceneLayout
from autospire.representation.scene_schema import validate_symbols
from autospire.training.batching import RecipeTrainingMemory
from autospire.training.rloo_math import TrainingBatchLosses, TrainingLossRequest
from kernels.actor import use_actor_kernels, use_scene_kernels
from kernels.torch_device import ColumnTransfer, DeviceColumns, to_device
from kernels.torch_scene_attention import PackedSceneAttention

from .action_head import (
    ActionHead,
    CrossActionAttention,
    RecipePolicyDecision,
    RootSampling,
    _embedding_rows,
    _root_sampling,
    _root_segment_log_softmax,
    _root_uniforms,
    draw_key,
    encode_action_routes,
    sample_roots_arrays,
    uniform_from_key,
)
from .critic import (
    CriticHead,
    PreparedCriticInputs,
    _CriticPlan,
    _ScaleGrad,
    bind_critic_inputs,
    critic_from_prepared,
    plan_critic_batch,
)
from .frozen_weights import FrozenLinear
from .layers import (
    TransformerLayer,
    TransformerStack,
    clear_training_weights,
    pad_tokens,
    policy_linear,
    policy_norm,
    refresh_training_weights,
    select_rows,
)
from .recipe_embedding import EntityRecipeEncoder
from .scene_encoder import PreparedScene, SceneEncoder
from .successor import (
    SuccessorHead,
    _PCGradSplit,
    _PreparedSuccessorBatch,
    _SceneTeacher,
    _unit_rms_norm,
    prepare_successor_batch,
)
from .visible_round import VisibleRound

__all__ = [
    "PreparedCriticInputs", "PreparedRecipeDecision", "PreparedTrainingBatch", "RecipePolicy", "RecipePolicyDecision",
    "RecipeStep", "RecipeTargets", "forced_recipe_action",
    "draw_key", "uniform_from_key",
]

# Re-exported internal symbols used by tests and diagnostics.
_REEXPORTS = (
    _PCGradSplit, _ScaleGrad, _unit_rms_norm, _embedding_rows, _root_segment_log_softmax,
    CrossActionAttention, RootSampling,
)

type _StepMetadata = tuple[RecipeStep, bool, bool]


@dataclass(frozen=True, slots=True, eq=False)
class PreparedRootBatch:
    entities: PreparedRecipeBatch | tuple[PreparedRecipeBatch, ...]
    scene: PreparedScene
    plan: PackedScenePlan
    actions: PackedActionBatch | None
    sampling: RootSampling
    attention: PackedSceneAttention | None
    transfer: ColumnTransfer | None = None
    uploaded: DeviceColumns | None = None
    raw_scene_layouts: tuple[SceneEncoding, ...] | None = None
    raw_action_items: tuple[PreparedRecipeDecision, ...] | None = None

    def packed_entities(self) -> PreparedRecipeBatch:
        """Only eager execution needs a contiguous, unpadded entity batch."""
        if isinstance(self.entities, tuple):
            return concat_prepared_recipe_batches(self.entities)
        return self.entities

    def bind(self, device: torch.device) -> PreparedRootBatch:
        """Each replay uploads fresh views on the sampling stream, never the packing worker."""
        if self.transfer is None or (use_scene_kernels(device) and not use_actor_kernels(device)):
            return self
        uploaded = self.transfer.bind(device)
        assert self.actions is not None
        draws = (uploaded[self.sampling.uniforms], uploaded[self.actions.root_starts]) if use_actor_kernels(device) else None
        return replace(self, uploaded=uploaded, sampling=replace(self.sampling, draws=draws, uploaded=uploaded))


@dataclass(frozen=True, slots=True, eq=False)
class _ScenePack:
    tokens: torch.Tensor
    starts: tuple[int, ...]
    output_spans: tuple[tuple[int, int], ...]
    character_slices: tuple[tuple[str, int, int], ...]
    attention: PackedSceneAttention | None


@dataclass(frozen=True, slots=True, eq=False)
class PreparedTrainingBatch:
    actor: tuple[int, ...]
    scene: PreparedScene | None
    plan: PackedScenePlan | None
    entities: PreparedRecipeBatch | None
    attention: PackedSceneAttention | None
    policy_items: tuple[PreparedRecipeDecision, ...]
    policy_key_spans: tuple[tuple[int, int], ...]
    policy_output_spans: tuple[tuple[int, int], ...]
    actions: PackedActionBatch | None
    transfer: ColumnTransfer | None
    successor_batch: _PreparedSuccessorBatch | None
    root_indices: NDArray[np.int64] | None
    critic: _CriticPlan | None


class RecipePolicy(nn.Module):
    configuration: ModelConfig

    def __init__(
        self, table_size: int, width: int, *, operations: Sequence[str], roles: Sequence[str],
        compute_dtype: torch.dtype | str = torch.float32, heads: int = 1, schedule: str = "A | B",
        critic: CriticConfig | None = None, critic_move_count: int = 0,
        character_experts: CharacterExpertsConfig | None = None,
        noncombat_map_depth: int = DEFAULT_NONCOMBAT_MAP_DEPTH,
        logit_softcap: float | None = None,
        numeric_symbol_ids: Sequence[int] | None = None,
    ) -> None:
        super().__init__()
        critic_config = CriticConfig() if critic is None else critic
        self.entities = EntityRecipeEncoder(
            table_size, width, compute_dtype, numeric_symbol_ids=numeric_symbol_ids,
        )
        from autospire.engine.rollout import _OPERATIONS as _NATIVE_OPS
        from autospire.engine.rollout import _ROLES as _NATIVE_ROLES

        op_ids = validate_symbols(operations)
        role_ids = validate_symbols(roles)
        self._operation_ids = _NATIVE_OPS if op_ids == _NATIVE_OPS else op_ids
        self._role_ids = _NATIVE_ROLES if role_ids == _NATIVE_ROLES else role_ids
        self.noncombat_map_depth = noncombat_map_depth
        self.logit_softcap = logit_softcap
        self.scene_encoder = SceneEncoder(width, heads=heads)
        self.operation_embeddings = nn.Embedding(len(operations), width)
        self.role_embeddings = nn.Embedding(len(roles), width)
        self.scalar_weight = nn.Parameter(torch.randn(width) * width**-0.5)
        self.position_weight = nn.Parameter(torch.randn(width) * width**-0.5)

        # Interactive action head over contextualized scene rows.
        self.action_head = ActionHead(width, heads, logit_softcap=logit_softcap)

        actor, successor = parse_scene_schedule(schedule)
        actor_symbols = validate_symbols(tuple(dict.fromkeys(actor)))
        successor_symbols = validate_symbols(tuple(dict.fromkeys(successor)))
        scene_hidden = scene_feed_forward_width(width)
        self._scene_feed_forward_width = scene_hidden
        self._character_experts = character_experts
        if character_experts is not None:
            if not set(character_experts.layers) <= set(actor_symbols):
                raise RecipeError("characterExperts.layers must be a subset of actor scene layers")
            self._character_names = character_experts.characters
            self._character_by_normalized = {
                normalize_character_name(name): name for name in self._character_names
            }
            self._expert_block_indices = frozenset(actor_symbols[symbol] for symbol in character_experts.layers)
        else:
            self._character_names = ()
            self._character_by_normalized = {}
            self._expert_block_indices = frozenset()

        self.scene = TransformerStack(
            width, heads, len(actor_symbols), scene_hidden,
            expert_layers=tuple(sorted(self._expert_block_indices)),
            shared_hidden=character_experts.shared_width if character_experts is not None else None,
            expert_hidden=character_experts.expert_width if character_experts is not None else None,
            characters=self._character_names,
        )
        self.successor_head = SuccessorHead(
            width, heads, len(successor_symbols), scene_hidden,
            tuple(successor_symbols[symbol] for symbol in successor),
        )

        self._actor_order = tuple(actor_symbols[symbol] for symbol in actor)
        self._head_width = width // heads
        self._online_buckets: Counter[str] = Counter()

        self.scene_summary = nn.Parameter(torch.randn(1, width) * width**-0.5)
        self.removed = nn.Parameter(torch.randn(width) * width**-0.5)
        self.critic = CriticHead(
            width, critic_move_count, heads=heads, layers=critic_config.layers, feed_forward_width=scene_hidden,
            compute_dtype=self.entities.compute_dtype, readout_layers=critic_config.readout_layers,
            characters=self._character_names,
            shared_hidden=character_experts.shared_width if character_experts is not None else None,
            expert_hidden=character_experts.expert_width if character_experts is not None else None,
        )
        self._critic_configuration = critic_config
        self._cache_frozen = False
        self._frozen_cache_valid = False

    @property
    def device(self) -> torch.device:
        return self.entities.embedding.weight.device

    def project(self, layer: nn.Linear, inputs: torch.Tensor) -> torch.Tensor:
        dtype = self.entities.compute_dtype if inputs.is_cuda else torch.float32
        return policy_linear(layer, inputs.to(dtype))

    @property
    def has_character_experts(self) -> bool:
        return self._character_experts is not None

    def resolve_character(self, character: str | None) -> str:
        if character is None:
            raise RecipeError("Character expert policy requires a character identity")
        canonical = self._character_by_normalized.get(character)
        if canonical is None:
            canonical = self._character_by_normalized.get(normalize_character_name(character))
        if canonical is None:
            raise RecipeError(f"Unknown character for character experts: {character}")
        return canonical

    def active_parameter_count(self) -> int:
        if not self.has_character_experts:
            return sum(param.numel() for param in self.parameters())
        active_marker = f".character_experts.{self._character_names[0]}."
        return sum(
            param.numel() for name, param in self.named_parameters()
            if ".character_experts." not in name or active_marker in name
        )

    @staticmethod
    def _block_weight_states(blocks: Sequence[TransformerLayer]) -> tuple[bool | None, ...]:
        return tuple(None if block.compute_weights is None else block.compute_weights.frozen for block in blocks)

    @staticmethod
    def _restore_block_weights(
        blocks: Sequence[TransformerLayer], states: Sequence[bool | None], dtype: torch.dtype,
    ) -> None:
        for block, was_frozen in zip(blocks, states, strict=True):
            if was_frozen is None:
                block.clear_compute_weights(release=False)
            else:
                block.publish_compute_weights(dtype, frozen=was_frozen, check_versions=True)

    @contextmanager
    def frozen_weights(self, *, critic_only: bool = False) -> Generator[None]:
        """Use one immutable parameter snapshot across learner microbatches."""
        with torch.no_grad():
            if self._frozen_cache_valid:
                yield
                return
            compute_dtype = self.entities.compute_dtype
            prev_critic = self._block_weight_states(self.critic.transformer.blocks)
            if critic_only:
                try:
                    self.entities.publish_compute_weights()
                    self.publish_compute_weights("critic", check_versions=True)
                    yield
                finally:
                    self.entities.clear_compute_weights(release=False)
                    self.critic.clear_compute_weights(release=False, clear_blocks=False)
                    self._restore_block_weights(self.critic.transformer.blocks, prev_critic, compute_dtype)
                return
            prev_scene = self._block_weight_states(self.scene.blocks)
            prev_entities_active = self.entities._embedding_buf.active
            prev_critic_proj_active = any(layer.frozen for layer in self.critic.projections)
            try:
                self._cache_frozen = True
                self.publish_compute_weights("all", check_versions=True)
                yield
            finally:
                self._cache_frozen = False
                self._frozen_cache_valid = False
                if not prev_entities_active:
                    self.entities.clear_compute_weights(release=False)
                self._clear_frozen_linears(self.scene_encoder, release=False)
                self._clear_frozen_linears(self.action_head, release=False)
                if not prev_critic_proj_active:
                    self.critic.clear_compute_weights(release=False, clear_blocks=False)
                self._restore_block_weights(self.critic.transformer.blocks, prev_critic, compute_dtype)
                self._restore_block_weights(self.scene.blocks, prev_scene, compute_dtype)

    def enable_frozen_cache(self) -> None:
        self._cache_frozen = True
        self.publish_compute_weights("all")

    def disable_frozen_cache(self) -> None:
        self._cache_frozen = False
        self.clear_compute_weights("all", release=False)

    @staticmethod
    def _publish_frozen_linears(module: nn.Module, dtype: torch.dtype) -> None:
        for layer in module.modules():
            if isinstance(layer, FrozenLinear):
                layer.publish_compute_weights(dtype)

    @staticmethod
    def _clear_frozen_linears(module: nn.Module, *, release: bool) -> None:
        for layer in module.modules():
            if isinstance(layer, FrozenLinear):
                layer.clear_compute_weights(release=release)

    def _publish_non_scene_weights(
        self, *, publish_critic_blocks: bool = True, check_versions: bool = False,
    ) -> None:
        self.entities.publish_compute_weights()
        if self.device.type == "cuda":
            self._publish_frozen_linears(self.scene_encoder, self.entities.compute_dtype)
            self._publish_frozen_linears(self.action_head, self.entities.compute_dtype)
        self.critic.publish_compute_weights(
            self.entities.compute_dtype, publish_blocks=publish_critic_blocks, check_versions=check_versions,
        )

    def publish_compute_weights(
        self, scope: Literal["all", "critic", "training"] = "all", *, check_versions: bool = False,
    ) -> None:
        compute_dtype = self.entities.compute_dtype
        if scope == "training":
            if self.device.type == "cuda" and compute_dtype == torch.bfloat16:
                refresh_training_weights(self)
            return
        if scope == "critic":
            self.critic.publish_compute_weights(compute_dtype, check_versions=check_versions)
            return
        device = self.device
        first_qkv = (
            self.scene.blocks[0].self_attention.qkv_proj.frozen_weight
            if self.scene.blocks else None
        )
        if first_qkv is not None and (first_qkv.device != device or first_qkv.dtype != compute_dtype):
            self.clear_compute_weights("all", release=True)
        self._publish_non_scene_weights(check_versions=check_versions)
        for block in self.scene.blocks:
            block.publish_compute_weights(compute_dtype, frozen=True, check_versions=check_versions)
        self._frozen_cache_valid = True

    def clear_compute_weights(
        self, scope: Literal["all", "critic", "training"] = "all", *, release: bool = False,
    ) -> None:
        if scope == "training":
            clear_training_weights(self, release=release)
            return
        if scope == "critic":
            self.critic.clear_compute_weights(release=release)
            return
        self._frozen_cache_valid = False
        self.entities.clear_compute_weights(release=release)
        self._clear_frozen_linears(self.scene_encoder, release=release)
        self._clear_frozen_linears(self.action_head, release=release)
        self.clear_compute_weights("critic", release=release)
        for block in self.scene.blocks:
            block.clear_compute_weights(release=release)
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
    ) -> RecipePolicy:
        target_device = self.device
        state = {
            name: tensor.to(device=target_device)
            for name, tensor in (weights.items() if isinstance(weights, Mapping) else weights)
        }
        self.load_state_dict(state, strict=strict)
        if self._cache_frozen:
            self.publish_compute_weights("all")
        else:
            self.clear_compute_weights("all", release=False)
        return self

    def scene_compile_metrics(self) -> JSONObject:
        return {"online_input_buckets": dict(self._online_buckets),
                "cuda_graph_cumulative": dict(self.scene.cuda_graph_stats())}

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

    def scene_ema_sources(self) -> dict[str, torch.Tensor]:
        """Borrow live encoder tensors to check the EMA layout without initializing a teacher."""
        return _SceneTeacher(self.entities, self.scene_encoder).weight_views()

    def scene_ema_parameters(self) -> dict[str, torch.Tensor]:
        teacher = self.successor_head.initialize_teacher(self.entities, self.scene_encoder, self.device)
        return {key: value.clone() for key, value in teacher.weight_views().items()}

    def load_scene_ema_parameters(self, weights: Mapping[str, torch.Tensor]) -> None:
        self.successor_head.initialize_teacher(self.entities, self.scene_encoder, self.device).load(
            weights, device=self.device,
        )

    @torch.no_grad()
    def advance_scene_ema(self, decay: float) -> None:
        self.successor_head.advance_ema(self.entities, self.scene_encoder, decay, self.device)

    def _encode_action_routes(
        self, routes: ActionRoutes, *, row_source: torch.Tensor, preview_source: torch.Tensor | None = None,
        uploaded: DeviceColumns | None = None,
    ) -> torch.Tensor:
        return encode_action_routes(
            routes, device=self.device, width=self.entities.width,
            operation_embeddings=self.operation_embeddings, role_embeddings=self.role_embeddings,
            scalar_weight=self.scalar_weight, position_weight=self.position_weight,
            row_source=row_source, preview_source=preview_source, uploaded=uploaded,
        )

    @property
    def _entity_offset(self) -> int:
        return 1

    def prepare_root_batch(
        self, items: Sequence[PreparedRecipeDecision], keys: Sequence[int],
        *, resident: bool = False,
        plan: PackedScenePlan | None = None,
    ) -> PreparedRootBatch:
        layouts = [item.encoding for item in items]
        if resident:
            scene_starts = tuple(accumulate((layout.row_count for layout in layouts), initial=0))
            scene = PreparedScene(scene_starts, None, [], None, [], None, None)
        else:
            scene = self.scene_encoder.prepare(layouts)
        if plan is None:
            characters = [self.resolve_character(item.character) for item in items] if self.has_character_experts else None
            plan = plan_scene_gather(layouts, scene.starts, characters=characters)
        if resident:
            sampling = RootSampling(max(len(item.actions.operations) for item in items), 0, None, None, _root_uniforms(keys))
            parts = tuple(item.entities for item in items)
            return PreparedRootBatch(
                parts, scene, plan, None, sampling, None,
                raw_scene_layouts=tuple(layouts),
                raw_action_items=tuple(items),
            )
        actions = pack_decision_actions(
            items, tuple(pairwise(scene.starts)), plan.output_spans, entity_offset=self._entity_offset,
        )
        starts = actions.root_starts
        sampling = _root_sampling([len(item.actions.operations) for item in items], starts[:-1], starts[-1], keys)
        fused = use_scene_kernels(self.device)
        attention = PackedSceneAttention.for_layout(
            plan.starts, head_width=self._head_width, dtype=self.entities.compute_dtype, device=self.device,
        ).prepare()
        integers = (
            scene.indices, plan.gather,
            None if fused else sampling.gather, None if fused else sampling.last,
            actions.output_starts, actions.root_owners, actions.root_starts, actions.routes.packed,
        )
        floats = (scene.weights, sampling.uniforms)
        slab = native_slab.pack(self.device, integers, floats, rows=[item.entities.as_rows() for item in items])
        if slab is not None:
            transfer, entities = slab
            assert entities is not None
        else:
            entities = concat_prepared_recipe_batches([item.entities for item in items])
            transfer = ColumnTransfer(
                (entities.indices, entities.offsets, *integers), (entities.coefficients, *floats),
            ) if fused else None
        return PreparedRootBatch(entities, scene, plan, actions, sampling, attention, transfer)

    def _encoded_entities(
        self, prepared: Sequence[PreparedRecipeDecision], root: PreparedRootBatch | None = None,
    ) -> torch.Tensor:
        if root is not None:
            return self.entities.encode_prepared(root.packed_entities(), root.uploaded)
        return self.entities.encode_packed_batches([item.entities for item in prepared])

    def _scene_pack_encoded(
        self, prepared: Sequence[PreparedRecipeDecision], entities: torch.Tensor | None,
        root: PreparedRootBatch | None = None,
    ) -> tuple[_ScenePack, torch.Tensor, tuple[int, ...]]:
        """Encode scenes and assemble the padded backbone input in one gather."""
        device = self.device
        if root is None:
            layouts = [item.encoding for item in prepared]
            scene = self.scene_encoder.prepare(layouts)
            characters = [self.resolve_character(item.character) for item in prepared] if self.has_character_experts else None
            plan = plan_scene_gather(layouts, scene.starts, characters=characters)
            uploaded = None
            if entities is None:
                slab = native_slab.pack(
                    device, (scene.indices, plan.gather), (scene.weights,),
                    rows=[item.entities.as_rows() for item in prepared],
                )
                if slab is None:
                    entities = self._encoded_entities(prepared)
                else:
                    assert slab.recipes is not None
                    uploaded = slab.transfer.bind(device)
                    entities = self.entities.encode_prepared(slab.recipes, uploaded)
        else:
            scene, plan, uploaded = root.scene, root.plan, root.uploaded
            assert entities is not None
        encoded_entities, cold_tokens, key_starts = self.scene_encoder.encode_scene_prepared(scene, entities, uploaded)
        attention = None if root is None else root.attention
        pack = self._gather_scene(plan, encoded_entities, cold_tokens, uploaded, attention, pad=True)
        return pack, encoded_entities, key_starts

    def _gather_scene(
        self, plan: PackedScenePlan, entities: torch.Tensor, cold_tokens: torch.Tensor,
        uploaded: DeviceColumns | None, attention: PackedSceneAttention | None, *, pad: bool,
    ) -> _ScenePack:
        gather = uploaded[plan.gather] if uploaded is not None else to_device(plan.gather, self.device, dtype=torch.int32)
        if cold_tokens.shape[0]:
            pool = torch.cat((self.scene_summary.float(), entities.float(), cold_tokens.float()), dim=0)
        else:
            pool = torch.cat((self.scene_summary.float(), entities.float()), dim=0)
        tokens = select_rows(pool, gather)
        # Only the Actor needs static capacity. Exact training lengths also let
        # attention write out and dqkv without first zeroing the entire buffer.
        if pad:
            tokens = pad_tokens(tokens, plan.capacity)
        return _ScenePack(tokens, plan.starts, plan.output_spans, plan.character_slices, attention)

    def _scene_forward_packed(
        self, pack: _ScenePack, *, count: int, online: bool,
    ) -> torch.Tensor:
        if online:
            self._online_buckets[f"rows={len(pack.tokens)},segments={count}"] += 1
        compute_dtype = self.entities.compute_dtype
        character = (
            pack.character_slices[0][0]
            if self.has_character_experts and len(pack.character_slices) == 1
            else None
        )
        character_slices = pack.character_slices if self.has_character_experts else None
        layout = pack.attention or PackedSceneAttention.for_layout(
            pack.starts, head_width=self._head_width, dtype=compute_dtype, device=self.device,
        )
        attention = layout.bind()
        output = self.scene.packed(
            pack.tokens, attention, compute_dtype=compute_dtype, normalize=False,
            layer_order=self._actor_order,
            character=character,
            character_slices=character_slices,
        )
        return output[:pack.starts[-1]]

    def decisions(
        self, prepared: Sequence[PreparedRecipeDecision],
        *, root: PreparedRootBatch | None = None, online: bool = True,
    ) -> tuple[RecipePolicyDecision, ...]:
        if not prepared:
            return ()
        pack, encoded_entities, key_starts = self._scene_pack_encoded(
            prepared, self._encoded_entities(prepared, root), root,
        )
        packed_output = self._scene_forward_packed(pack, count=len(prepared), online=online)
        return self.action_head.score_decisions(
            prepared, device=self.device, compute_dtype=self.entities.compute_dtype,
            entity_offset=self._entity_offset, final_norm=self.scene.final_norm,
            operation_embeddings=self.operation_embeddings, role_embeddings=self.role_embeddings,
            scalar_weight=self.scalar_weight, position_weight=self.position_weight,
            packed_keys=encoded_entities, key_spans=tuple(pairwise(key_starts)),
            packed_output=packed_output, output_spans=pack.output_spans,
            packed_actions=None if root is None else root.actions, uploaded=None if root is None else root.uploaded,
        )

    def sample_roots_arrays(
        self, states: Sequence[RecipePolicyDecision], keys: Sequence[int],
        *, prepared: RootSampling | None = None, greedy: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Vectorized batch-width-invariant root sampling without host synchronization."""
        return sample_roots_arrays(
            states, keys, device=self.device, prepared=prepared, greedy=greedy, uniform_fn=uniform_from_key,
        )

    def _training_plan(self, requests: Sequence[TrainingLossRequest[RecipeStep]]) -> list[_StepMetadata]:
        return [
            (steps[pos], policy, difference and steps[pos].has_visible_targets)
            for steps, positions, flags, difference in requests
            for pos, policy in zip(positions, flags, strict=True)
        ]

    def _critic_plan(
        self, decisions: Sequence[RecipeStep | PreparedRecipeDecision], inputs: Sequence[CriticInputs],
        spans: Sequence[tuple[int, int]], *, entity_offset: int, characters: Sequence[str] | None = None,
    ) -> _CriticPlan:
        if self.has_character_experts and characters is None:
            characters = tuple(self.resolve_character(item.character) for item in decisions)
        return plan_critic_batch(
            self.critic, decisions, inputs, spans,
            entity_offset=entity_offset, device=self.device, characters=characters,
        )

    def _pack_visible_critic(
        self, steps: Sequence[RecipeStep], inputs: Sequence[CriticInputs], visible: VisibleRound,
    ) -> _CriticPlan:
        """Prepare host columns for one frozen batch, including partial episodes."""
        return self._critic_plan(steps, inputs, visible.spans(steps), entity_offset=1)

    @torch.no_grad()
    def _prepare_critic_inputs(
        self, steps: Sequence[RecipeStep], critic_inputs: Sequence[CriticInputs],
        *, visible_round: VisibleRound | None = None, compare_visible: bool = False,
        prepared: _CriticPlan | None = None,
    ) -> PreparedCriticInputs:
        """Gather the frozen Actor rows. Offline training can compute them from the decisions."""
        if visible_round is not None and not compare_visible:
            plan = prepared or self._pack_visible_critic(steps, critic_inputs, visible_round)
            return self._bind_critic_inputs(plan, visible_round)

        decisions = [
            step.prepared or self.prepare_decision(
                step.decision, layout=step.scene, encoding=step.encoding, character=step.character,
            )
            for step in steps
        ]
        pack, _, _ = self._scene_pack_encoded(decisions, None)
        output = self._scene_forward_packed(pack, count=len(decisions), online=False)
        if visible_round is not None:
            # Audit the visible rows only. Private anchors and layouts are bound once for the actual prediction.
            plan = prepared or self._pack_visible_critic(steps, critic_inputs, visible_round)
            result = self._bind_critic_inputs(plan, visible_round)
            check = plan_critic_anchors(decisions, critic_inputs, pack.output_spans, entity_offset=self._entity_offset)
            rows = to_device(check.visible_gather, self.device, dtype=torch.int32)
            visible_round.compare(result.packed_visible, policy_norm(self.scene.final_norm, select_rows(output, rows)))
            return result
        plan = self._critic_plan(decisions, critic_inputs, pack.output_spans, entity_offset=self._entity_offset)
        return self._bind_critic_inputs(plan, output)

    def _bind_critic_inputs(
        self, plan: _CriticPlan, source: torch.Tensor | VisibleRound, *, trunk_grad_scale: float | None = None,
    ) -> PreparedCriticInputs:
        return bind_critic_inputs(
            plan, source, device=self.device, final_norm=self.scene.final_norm,
            entities=self.entities, trunk_grad_scale=trunk_grad_scale,
        )

    def _critic_from_prepared(self, prepared: PreparedCriticInputs) -> torch.Tensor:
        return critic_from_prepared(self.critic, prepared, self.entities.embedding)

    def _training_attention(self, plan: PackedScenePlan) -> PackedSceneAttention:
        return PackedSceneAttention.for_layout(
            plan.starts, head_width=self._head_width, dtype=self.entities.compute_dtype, device=self.device,
        ).prepare()

    def prepare_training_batch(
        self, requests: Sequence[TrainingLossRequest[RecipeStep]], *, critic_inputs: Sequence[CriticInputs] | None = None,
    ) -> PreparedTrainingBatch:
        """Pure-CPU microbatch packing for training_batch_losses (safe to run on a background thread)."""
        device = self.device
        metadata = self._training_plan(requests)
        actor = tuple(
            i for i, (_, policy, difference) in enumerate(metadata) if policy or difference or critic_inputs is not None
        )
        if not actor:
            return PreparedTrainingBatch(
                (), None, None, None, None, (), (), (), None, None, None, None, None,
            )

        prepared_decisions: dict[int, PreparedRecipeDecision] = {}
        for i in actor:
            step = metadata[i][0]
            prepared_decisions[i] = step.prepared or self.prepare_decision(
                step.decision, layout=step.scene, encoding=step.encoding, character=step.character,
            )
        actor_items = tuple(prepared_decisions.values())
        successor = tuple(i for i in actor if metadata[i][2])

        layouts = [item.encoding for item in actor_items]
        scene = self.scene_encoder.prepare(layouts)
        characters = [self.resolve_character(item.character) for item in actor_items] if self.has_character_experts else None
        plan = plan_scene_gather(layouts, scene.starts, characters=characters)
        attention = self._training_attention(plan)
        critic = None
        if critic_inputs is not None:
            critic = self._critic_plan(
                actor_items, critic_inputs, plan.output_spans, entity_offset=self._entity_offset, characters=characters,
            )

        policy_items_list: list[PreparedRecipeDecision] = []
        policy_key_spans_list: list[tuple[int, int]] = []
        policy_output_spans_list: list[tuple[int, int]] = []
        for pos, i in enumerate(actor):
            if metadata[i][1]:
                policy_items_list.append(prepared_decisions[i])
                policy_key_spans_list.append((scene.starts[pos], scene.starts[pos + 1]))
                policy_output_spans_list.append(plan.output_spans[pos])
        policy_items = tuple(policy_items_list)
        policy_key_spans = tuple(policy_key_spans_list)
        policy_output_spans = tuple(policy_output_spans_list)
        actions = (
            pack_decision_actions(policy_items, policy_key_spans, policy_output_spans, entity_offset=self._entity_offset)
            if policy_items else None
        )
        integers = (
            scene.indices, plan.gather,
            actions.output_starts if actions is not None else None,
            actions.root_owners if actions is not None else None,
            actions.root_starts if actions is not None else None,
            actions.routes.packed if actions is not None else None,
        )
        slab = native_slab.pack(
            device, integers, (scene.weights,), rows=[item.entities.as_rows() for item in actor_items],
        )
        if slab is not None:
            transfer, entities_batch = slab.transfer, slab.recipes
            assert entities_batch is not None
        else:
            transfer = None
            entities_batch = concat_prepared_recipe_batches([item.entities for item in actor_items])

        successor_batch: _PreparedSuccessorBatch | None = None
        if successor:
            successor_batch = prepare_successor_batch(
                plan, actor, successor, prepared_decisions, [row[0] for row in metadata],
                entity_offset=self._entity_offset, operation_ids=self._operation_ids, role_ids=self._role_ids,
                scene_encoder=self.scene_encoder, successor_order=self.successor_head.order,
                head_width=self._head_width, compute_dtype=self.entities.compute_dtype, device=device,
            )

        root_indices_arr: NDArray[np.int64] | None = None
        if actions is not None:
            ordinals = np.asarray([step.command_ordinal for step, policy, _ in metadata if policy], dtype=np.int64)
            if np.any((ordinals < 0) | (ordinals >= np.diff(actions.root_starts))):
                raise RecipeError("Recipe command is outside the decision routes")
            root_indices_arr = actions.root_starts[:-1] + ordinals

        return PreparedTrainingBatch(
            actor, scene, plan, entities_batch, attention,
            policy_items, policy_key_spans, policy_output_spans, actions, transfer,
            successor_batch, root_indices_arr, critic,
        )

    def training_batch_losses(
        self, requests: Sequence[TrainingLossRequest[RecipeStep]], *,
        critic_inputs: Sequence[CriticInputs] | None = None, critic_trunk_grad_scale: float = DEFAULT_CRITIC_TRUNK_GRAD_SCALE,
        pcgrad_cap: float | None = None, pcgrad_stats_sink: list[torch.Tensor] | None = None,
        prepared: PreparedTrainingBatch | None = None,
    ) -> TrainingBatchLosses[torch.Tensor]:
        device = self.device
        batch = self.prepare_training_batch(requests, critic_inputs=critic_inputs) if prepared is None else prepared
        empty = torch.empty(0, dtype=torch.float32, device=device)
        actor = batch.actor
        if not actor:
            return TrainingBatchLosses(empty, empty, empty)

        # Run the detached teacher before retaining the student forward activations.
        successor = batch.successor_batch
        targets = (
            self.successor_head.targets_from_prepared(
                successor.teacher, entities=self.entities, scene_encoder=self.scene_encoder,
                removed=self.removed, device=device,
            )
            if successor is not None else empty
        )
        assert batch.scene is not None and batch.plan is not None and batch.entities is not None
        uploaded = None if batch.transfer is None else batch.transfer.bind(device)
        entities = self.entities.encode_prepared(batch.entities, uploaded)
        encoded_entities, cold_tokens, _ = self.scene_encoder.encode_scene_prepared(batch.scene, entities, uploaded)
        pack = self._gather_scene(batch.plan, encoded_entities, cold_tokens, uploaded, batch.attention, pad=False)
        packed_output = self._scene_forward_packed(pack, count=len(actor), online=False)

        if successor is not None and pcgrad_cap is not None:
            policy_output, successor_output, critic_output = _PCGradSplit.apply(
                packed_output[:pack.starts[-1]], pcgrad_cap, pcgrad_stats_sink,
            )
        else:
            policy_output = successor_output = critic_output = packed_output

        critic_logits = None
        if batch.critic is not None:
            inputs = self._bind_critic_inputs(batch.critic, critic_output, trunk_grad_scale=critic_trunk_grad_scale)
            critic_logits = self._critic_from_prepared(inputs)

        policy_states = self.action_head.score_decisions(
            batch.policy_items, device=device, compute_dtype=self.entities.compute_dtype,
            entity_offset=self._entity_offset, final_norm=self.scene.final_norm,
            operation_embeddings=self.operation_embeddings, role_embeddings=self.role_embeddings,
            scalar_weight=self.scalar_weight, position_weight=self.position_weight,
            packed_keys=encoded_entities, key_spans=batch.policy_key_spans,
            packed_output=policy_output, output_spans=batch.policy_output_spans,
            compute_entropy=True, packed_actions=batch.actions, uploaded=uploaded,
        )

        difference_values = (
            self.successor_head.losses(
                successor_output, successor, targets,
                device=device, compute_dtype=self.entities.compute_dtype,
                operation_embeddings=self.operation_embeddings, role_embeddings=self.role_embeddings,
                scalar_weight=self.scalar_weight, position_weight=self.position_weight,
            )
            if successor is not None else empty
        )

        selected_lp = entropy = empty
        choice_counts: torch.Tensor | None = None
        if policy_states:
            assert batch.root_indices is not None
            roots = policy_states[0]
            selected_lp = roots._packed_log_probs.index_select(0, to_device(batch.root_indices, device, dtype=torch.long))
            assert roots._packed_root_entropies is not None
            entropy = roots._packed_root_entropies
            choice_counts = torch.tensor(
                [state._root_stop - state._root_start for state in policy_states],
                dtype=torch.int32, device=device,
            )
        return TrainingBatchLosses(selected_lp, difference_values, entropy, critic_logits, choice_counts)

    @torch.no_grad()
    def training_critic_values(
        self, requests: Sequence[TrainingLossRequest[RecipeStep]], *,
        critic_inputs: Sequence[CriticInputs], visible_round: VisibleRound | None = None,
        compare_visible: bool = False, prepared: object | None = None,
    ) -> torch.Tensor:
        """Return an [N, 3] matrix of FP32 conditional act-boss logits."""
        steps = [steps[position] for steps, positions, _, _ in requests for position in positions]
        if not steps:
            return torch.empty((0, 3), dtype=torch.float32, device=self.device)
        assert prepared is None or isinstance(prepared, _CriticPlan)
        inputs = self._prepare_critic_inputs(
            steps, critic_inputs, visible_round=visible_round,
            compare_visible=compare_visible, prepared=prepared,
        )
        return self._critic_from_prepared(inputs)

    def training_memory(self, active_bytes: int, gradient_bytes: int) -> RecipeTrainingMemory:
        layer = self.scene.blocks[0]
        heads = layer.self_attention.num_heads
        base_hidden = self._scene_feed_forward_width
        scene_hidden = max(
            base_hidden,
            *(block.active_feed_forward_width for block in self.scene.blocks),
        )
        critic_hidden = max(
            (block.active_feed_forward_width for block in self.critic.transformer.blocks),
            default=base_hidden,
        )
        critic = self._critic_configuration
        triton_attention = PackedSceneAttention.uses_triton(
            head_width=self._head_width, dtype=self.entities.compute_dtype, device=self.device,
        )
        return RecipeTrainingMemory(
            active_bytes=active_bytes, gradient_bytes=gradient_bytes, width=self.entities.width,
            heads=heads, scene_layers=len(self._actor_order),
            successor_layers=len(self.successor_head.order),
            scene_hidden=scene_hidden, scene_compute_bytes=self.entities.compute_dtype.itemsize,
            critic_layers=critic.layers,
            critic_feed_forward=critic_hidden,
            triton_attention=triton_attention,
        )

    def training_memory_columns(
        self,
        records: Sequence[PlanningCounts[int] | tuple[int, int, int, int]] | NDArray[np.int32] | NDArray[np.int64],
        policy: NDArray[np.bool_],
        difference: NDArray[np.bool_],
    ) -> NDArray[np.int64]:
        return decision_columns(records, policy, difference, width=self.entities.width)

    def training_memory_work(
        self, steps: Sequence[RecipeStep], *, include_policy: Sequence[bool], include_difference: Sequence[bool],
    ) -> tuple[RecipeDecisionWork, ...]:
        columns = self.training_memory_columns(
            [step.planning for step in steps], np.asarray(include_policy, dtype=np.bool_),
            np.asarray(include_difference, dtype=np.bool_),
        )
        return tuple(RecipeDecisionWork(*row) for row in columns.T.tolist())
