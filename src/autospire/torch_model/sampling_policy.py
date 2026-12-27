"""Pure public inference policy: scene encoder, shared Transformer trunk, and interactive action head."""

from __future__ import annotations

from collections import Counter
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from itertools import accumulate, pairwise
from typing import Any, Literal, Self, cast

import torch
from torch import nn

from autospire.config import (
    DEFAULT_NONCOMBAT_MAP_DEPTH,
    CharacterExpertsConfig,
    ModelConfig,
    SceneExpertsConfig,
    normalize_character_name,
    parse_scene_schedule,
    scene_feed_forward_width,
)
from autospire.json_types import JSONObject
from autospire.recipes import DecisionRecipes, RecipeError
from autospire.representation.packing import (
    PackedActionBatch,
    PackedScenePlan,
    PreparedRecipeBatch,
    concat_prepared_recipe_batches,
    pack_decision_actions,
    pack_slab,
    plan_scene_gather,
    prepare_decision,
)
from autospire.representation.recipe_steps import ActionRoutes, PreparedRecipeDecision
from autospire.representation.scene_layout import SceneEncoding, SceneLayout
from autospire.representation.scene_schema import SCENE_KINDS, validate_symbols
from kernels.actor import use_actor_kernels, use_scene_kernels
from kernels.torch_device import ColumnTransfer, DeviceColumns, to_device
from kernels.torch_scene_attention import PackedSceneAttention

from .action_head import (
    ActionHead,
    FrozenSceneActionHeads,
    RecipePolicyDecision,
    RootSampling,
    _root_sampling,
    _root_uniforms,
    draw_key,
    encode_action_routes,
    sample_roots_arrays,
    score_decisions_with_heads,
    uniform_from_key,
)
from .frozen_weights import FrozenLinear
from .layers import (
    TransformerLayer,
    TransformerStack,
    clear_training_weights,
    pad_tokens,
    policy_linear,
    refresh_training_weights,
    select_rows,
)
from .recipe_embedding import EntityRecipeEncoder
from .scene_encoder import PreparedScene, SceneEncoder

__all__ = [
    "PreparedRootBatch",
    "RecipePolicyDecision",
    "SamplingPolicy",
    "draw_key",
    "uniform_from_key",
]

_TRAINING_ONLY_PREFIXES = ("critic.", "successor_head.", "scene_encoder_ema.")
_TRAINING_ONLY_KEYS = frozenset({"removed"})


def _is_training_only_weight_key(name: str) -> bool:
    return name in _TRAINING_ONLY_KEYS or name.startswith(_TRAINING_ONLY_PREFIXES)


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
    scene_slices: tuple[tuple[str, int, int], ...] = ()


def _rle_scene_slices(
    output_spans: Sequence[tuple[int, int]],
    scenes: Sequence[str],
) -> tuple[tuple[str, int, int], ...]:
    """Order packed scene spans by start offset and merge adjacent runs sharing a scene."""
    if not output_spans:
        return ()
    ordered = sorted(
        ((start, stop, scene) for (start, stop), scene in zip(output_spans, scenes, strict=True)),
        key=lambda item: item[0],
    )
    slices: list[tuple[str, int, int]] = []
    cur_start, cur_stop, cur_scene = ordered[0]
    for start, stop, scene in ordered[1:]:
        if scene == cur_scene and start == cur_stop:
            cur_stop = stop
        else:
            slices.append((cur_scene, cur_start, cur_stop))
            cur_start, cur_stop, cur_scene = start, stop, scene
    slices.append((cur_scene, cur_start, cur_stop))
    return tuple(slices)


class SamplingPolicy(nn.Module):
    configuration: ModelConfig

    def __init__(
        self,
        table_size: int,
        width: int,
        *,
        operations: Sequence[str],
        roles: Sequence[str],
        compute_dtype: torch.dtype | str = torch.float32,
        heads: int = 1,
        schedule: str = "A | B",
        character_experts: CharacterExpertsConfig | None = None,
        scene_experts: SceneExpertsConfig | None = None,
        scene_action_heads: bool = False,
        noncombat_map_depth: int = DEFAULT_NONCOMBAT_MAP_DEPTH,
        logit_softcap: float | None = None,
        numeric_symbol_ids: Sequence[int] | None = None,
    ) -> None:
        super().__init__()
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
        self._scene_action_heads_enabled = bool(scene_action_heads)
        # V3 couples each scalar operand value to its role direction via a 2D [num_roles, width] table;
        # V2 keeps the legacy 1D [width] parameter so frozen V2 teachers load verbatim.
        scalar_shape: tuple[int, ...] = (len(roles), width) if self._scene_action_heads_enabled else (width,)
        self.scalar_weight = nn.Parameter(torch.randn(scalar_shape) * width**-0.5)
        self.position_weight = nn.Parameter(torch.randn(width) * width**-0.5)

        # Interactive action head(s) over contextualized scene rows.
        if self._scene_action_heads_enabled:
            self.action_head: ActionHead | None = None
            self.scene_action_heads: Mapping[str, ActionHead] | None = cast(
                Mapping[str, ActionHead],
                nn.ModuleDict({name: ActionHead(width, heads, logit_softcap=logit_softcap) for name in SCENE_KINDS}),
            )
        else:
            self.action_head = ActionHead(width, heads, logit_softcap=logit_softcap)
            self.scene_action_heads = None

        actor, successor = parse_scene_schedule(schedule)
        actor_symbols = validate_symbols(tuple(dict.fromkeys(actor)))
        scene_hidden = scene_feed_forward_width(width)
        self._scene_feed_forward_width = scene_hidden
        self._successor_schedule = successor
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

        self._scene_experts = scene_experts
        if scene_experts is not None:
            if not set(scene_experts.layers) <= set(actor_symbols):
                raise RecipeError("sceneExperts.layers must be a subset of actor scene layers")
            self._scene_names = scene_experts.scenes
            self._scene_name_set = frozenset(self._scene_names)
            self._scene_expert_block_indices = frozenset(actor_symbols[symbol] for symbol in scene_experts.layers)
        else:
            self._scene_names = ()
            self._scene_name_set = frozenset()
            self._scene_expert_block_indices = frozenset()

        self.scene = TransformerStack(
            width, heads, len(actor_symbols), scene_hidden,
            expert_layers=tuple(sorted(self._expert_block_indices)),
            shared_hidden=character_experts.shared_width if character_experts is not None else None,
            expert_hidden=character_experts.expert_width if character_experts is not None else None,
            characters=self._character_names,
            scene_expert_layers=tuple(sorted(self._scene_expert_block_indices)),
            scene_expert_hidden=scene_experts.expert_width if scene_experts is not None else None,
            scenes=self._scene_names,
        )

        self._actor_order = tuple(actor_symbols[symbol] for symbol in actor)
        self._head_width = width // heads
        self._online_buckets: Counter[str] = Counter()

        self.scene_summary = nn.Parameter(torch.randn(1, width) * width**-0.5)
        self._cache_frozen = False
        self._frozen_cache_valid = False
        self._frozen_scene_action_heads: FrozenSceneActionHeads | None = None

    @property
    def device(self) -> torch.device:
        return self.entities.embedding.weight.device

    @property
    def compute_dtype(self) -> torch.dtype:
        return self.entities.compute_dtype

    def project(self, layer: nn.Linear, inputs: torch.Tensor) -> torch.Tensor:
        dtype = self.entities.compute_dtype if inputs.is_cuda else torch.float32
        return policy_linear(layer, inputs.to(dtype))

    @property
    def has_character_experts(self) -> bool:
        return self._character_experts is not None

    @property
    def has_scene_experts(self) -> bool:
        return self._scene_experts is not None

    @property
    def has_scene_action_heads(self) -> bool:
        return self._scene_action_heads_enabled

    def _iter_action_heads(self) -> tuple[ActionHead, ...]:
        if self.scene_action_heads is not None:
            return tuple(self.scene_action_heads.values())
        assert self.action_head is not None
        return (self.action_head,)

    @property
    def _action_head_target(self) -> ActionHead | Mapping[str, ActionHead]:
        if self.scene_action_heads is not None:
            return self.scene_action_heads
        assert self.action_head is not None
        return self.action_head

    def resolve_character(self, character: str | None) -> str:
        if character is None:
            raise RecipeError("Character expert policy requires a character identity")
        canonical = self._character_by_normalized.get(character)
        if canonical is None:
            canonical = self._character_by_normalized.get(normalize_character_name(character))
        if canonical is None:
            raise RecipeError(f"Unknown character for character experts: {character}")
        return canonical

    def resolve_scene(self, scene_kind: int | str) -> str:
        if isinstance(scene_kind, int):
            if not 0 <= scene_kind < len(SCENE_KINDS):
                raise RecipeError(f"Invalid scene_kind index: {scene_kind}")
            name = SCENE_KINDS[scene_kind]
        else:
            name = scene_kind
        if name not in self._scene_name_set:
            raise RecipeError(f"Unknown scene for scene experts: {name}")
        return name

    def active_parameter_count(self) -> int:
        char_marker = f".character_experts.{self._character_names[0]}." if self.has_character_experts else None
        scene_marker = f".scene_experts.{self._scene_names[0]}." if self.has_scene_experts else None
        action_head_prefix = f"scene_action_heads.{SCENE_KINDS[0]}." if self.has_scene_action_heads else None
        total = 0
        seen: set[int] = set()
        for name, param in self.named_parameters():
            pid = id(param)
            if pid in seen:
                continue
            seen.add(pid)
            if char_marker is not None and ".character_experts." in name and char_marker not in name:
                continue
            if scene_marker is not None and ".scene_experts." in name and scene_marker not in name:
                continue
            if (
                action_head_prefix is not None
                and name.startswith("scene_action_heads.")
                and not name.startswith(action_head_prefix)
            ):
                continue
            if (
                name.startswith("critic.readout_norm_between.")
                or name.startswith("critic.readout_blocks_between.")
                or name.startswith("critic.readout_between.")
            ):
                continue
            total += param.numel()
        return total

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
    def frozen_weights(self) -> Generator[None]:
        """Use one immutable parameter snapshot across inference batches."""
        with torch.no_grad():
            if self._frozen_cache_valid:
                yield
                return
            compute_dtype = self.entities.compute_dtype
            prev_scene = self._block_weight_states(self.scene.blocks)
            prev_entities_active = self.entities._embedding_buf.active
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
                for head in self._iter_action_heads():
                    self._clear_frozen_linears(head, release=False)
                if self._frozen_scene_action_heads is not None:
                    self._frozen_scene_action_heads.active = False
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

    def _publish_frozen_scene_action_heads(self) -> None:
        if self.scene_action_heads is None:
            return
        dtype = self.entities.compute_dtype
        device = self.device
        existing = self._frozen_scene_action_heads
        if (
            existing is not None
            and existing.scorer_in_w.device == device
            and existing.scorer_in_w.dtype == dtype
        ):
            existing.refresh_from_heads(self.scene_action_heads)
        else:
            self._frozen_scene_action_heads = FrozenSceneActionHeads.from_heads(
                self.scene_action_heads, compute_dtype=dtype,
            )

    def _publish_non_scene_weights(self) -> None:
        self.entities.publish_compute_weights()
        if self.device.type == "cuda":
            self._publish_frozen_linears(self.scene_encoder, self.entities.compute_dtype)
            for head in self._iter_action_heads():
                self._publish_frozen_linears(head, self.entities.compute_dtype)
            if self.scene_action_heads is not None:
                self._publish_frozen_scene_action_heads()

    def publish_compute_weights(
        self, scope: Literal["all", "training"] = "all", *, check_versions: bool = False,
    ) -> None:
        compute_dtype = self.entities.compute_dtype
        if scope == "training":
            if self.device.type == "cuda" and compute_dtype == torch.bfloat16:
                refresh_training_weights(self)
            return
        device = self.device
        first_qkv = (
            self.scene.blocks[0].self_attention.qkv_proj.frozen_weight
            if self.scene.blocks else None
        )
        if first_qkv is not None and (first_qkv.device != device or first_qkv.dtype != compute_dtype):
            self.clear_compute_weights("all", release=True)
        self._publish_non_scene_weights()
        for block in self.scene.blocks:
            block.publish_compute_weights(compute_dtype, frozen=True, check_versions=check_versions)
        self._frozen_cache_valid = True

    def clear_compute_weights(
        self, scope: Literal["all", "training"] = "all", *, release: bool = False,
    ) -> None:
        if scope == "training":
            clear_training_weights(self, release=release)
            return
        self._frozen_cache_valid = False
        self.entities.clear_compute_weights(release=release)
        self._clear_frozen_linears(self.scene_encoder, release=release)
        for head in self._iter_action_heads():
            self._clear_frozen_linears(head, release=release)
        if release:
            self._frozen_scene_action_heads = None
        elif self._frozen_scene_action_heads is not None:
            self._frozen_scene_action_heads.active = False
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
            scene_names = [self.resolve_scene(item.scene_kind) for item in items] if self.has_scene_experts else None
            plan = plan_scene_gather(layouts, scene.starts, characters=characters, scenes=scene_names)
        if resident:
            sampling = RootSampling(max(len(item.actions.operations) for item in items), 0, None, None, _root_uniforms(keys))
            parts = tuple(item.entities for item in items)
            return PreparedRootBatch(
                parts, scene, plan, None, sampling, None,
                raw_scene_layouts=tuple(layouts),
                raw_action_items=tuple(items),
            )
        action_scene_kinds = tuple(item.scene_kind for item in items) if self.has_scene_action_heads else None
        actions = pack_decision_actions(
            items, tuple(pairwise(scene.starts)), plan.output_spans,
            entity_offset=self._entity_offset, scene_kinds=action_scene_kinds,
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
            *actions.scene_bucket_columns(),
        )
        floats = (scene.weights, sampling.uniforms)
        slab = pack_slab(self.device, integers, floats, rows=[item.entities.as_rows() for item in items])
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
            scene_names = [self.resolve_scene(item.scene_kind) for item in prepared] if self.has_scene_experts else None
            plan = plan_scene_gather(layouts, scene.starts, characters=characters, scenes=scene_names)
            uploaded = None
            if entities is None:
                slab = pack_slab(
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
        scene_slices = (
            _rle_scene_slices(plan.output_spans, [self.resolve_scene(item.scene_kind) for item in prepared])
            if self.has_scene_experts else ()
        )
        pack = self._gather_scene(
            plan, encoded_entities, cold_tokens, uploaded, attention, pad=True, scene_slices=scene_slices,
        )
        return pack, encoded_entities, key_starts

    def _gather_scene(
        self, plan: PackedScenePlan, entities: torch.Tensor, cold_tokens: torch.Tensor,
        uploaded: DeviceColumns | None, attention: PackedSceneAttention | None, *, pad: bool,
        scene_slices: tuple[tuple[str, int, int], ...] = (),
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
        return _ScenePack(tokens, plan.starts, plan.output_spans, plan.character_slices, attention, scene_slices)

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
        scene = (
            pack.scene_slices[0][0]
            if self.has_scene_experts and len(pack.scene_slices) == 1
            else None
        )
        scene_slices = pack.scene_slices if self.has_scene_experts else None
        layout = pack.attention or PackedSceneAttention.for_layout(
            pack.starts, head_width=self._head_width, dtype=compute_dtype, device=self.device,
        )
        attention = layout.bind()
        output = self.scene.packed(
            pack.tokens, attention, compute_dtype=compute_dtype, normalize=False,
            layer_order=self._actor_order,
            character=character,
            character_slices=character_slices,
            scene=scene,
            scene_slices=scene_slices,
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
        return score_decisions_with_heads(
            self._action_head_target,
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
