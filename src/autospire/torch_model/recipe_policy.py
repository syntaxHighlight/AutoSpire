"""Full training policy: SamplingPolicy plus privileged Critic, Successor head, and EMA scene teacher."""

from __future__ import annotations

from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Literal, Self

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

from autospire.config import (
    DEFAULT_CRITIC_TRUNK_GRAD_SCALE,
    DEFAULT_NONCOMBAT_MAP_DEPTH,
    CharacterExpertsConfig,
    CriticConfig,
)
from autospire.critic_inputs import CriticInputs
from autospire.engine import packing as native_slab
from autospire.recipes import RecipeError
from autospire.representation.packing import (
    PackedActionBatch,
    PackedScenePlan,
    PreparedRecipeBatch,
    concat_prepared_recipe_batches,
    pack_decision_actions,
    plan_critic_anchors,
    plan_scene_gather,
)
from autospire.representation.planning import PlanningCounts, RecipeDecisionWork, decision_columns
from autospire.representation.recipe_steps import (
    PreparedRecipeDecision,
    RecipeStep,
    RecipeTargets,
    forced_recipe_action,
)
from autospire.representation.scene_schema import validate_symbols
from autospire.training.batching import RecipeTrainingMemory
from autospire.training.rloo_math import TrainingBatchLosses, TrainingLossRequest
from kernels.torch_device import ColumnTransfer, to_device
from kernels.torch_scene_attention import PackedSceneAttention

from .action_head import (
    CrossActionAttention,
    RecipePolicyDecision,
    RootSampling,
    _embedding_rows,
    _root_segment_log_softmax,
    draw_key,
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
from .layers import policy_norm, select_rows
from .sampling_policy import PreparedRootBatch, SamplingPolicy
from .scene_encoder import PreparedScene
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
    "PreparedCriticInputs",
    "PreparedRecipeDecision",
    "PreparedRootBatch",
    "PreparedTrainingBatch",
    "RecipePolicy",
    "RecipePolicyDecision",
    "RecipeStep",
    "RecipeTargets",
    "SamplingPolicy",
    "draw_key",
    "forced_recipe_action",
    "uniform_from_key",
]

# Re-exported internal symbols used by tests and diagnostics.
_REEXPORTS = (
    _PCGradSplit,
    _ScaleGrad,
    _unit_rms_norm,
    _embedding_rows,
    _root_segment_log_softmax,
    CrossActionAttention,
    RootSampling,
)

type _StepMetadata = tuple[RecipeStep, bool, bool]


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


class RecipePolicy(SamplingPolicy):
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
        critic: CriticConfig | None = None,
        critic_move_count: int = 0,
        character_experts: CharacterExpertsConfig | None = None,
        noncombat_map_depth: int = DEFAULT_NONCOMBAT_MAP_DEPTH,
        logit_softcap: float | None = None,
        numeric_symbol_ids: Sequence[int] | None = None,
    ) -> None:
        super().__init__(
            table_size,
            width,
            operations=operations,
            roles=roles,
            compute_dtype=compute_dtype,
            heads=heads,
            schedule=schedule,
            character_experts=character_experts,
            noncombat_map_depth=noncombat_map_depth,
            logit_softcap=logit_softcap,
            numeric_symbol_ids=numeric_symbol_ids,
        )
        critic_config = CriticConfig() if critic is None else critic
        successor = self._successor_schedule
        successor_symbols = validate_symbols(tuple(dict.fromkeys(successor)))
        scene_hidden = self._scene_feed_forward_width

        self.successor_head = SuccessorHead(
            width,
            heads,
            len(successor_symbols),
            scene_hidden,
            tuple(successor_symbols[symbol] for symbol in successor),
        )
        self.removed = nn.Parameter(torch.randn(width) * width**-0.5)
        self.critic = CriticHead(
            width,
            critic_move_count,
            heads=heads,
            layers=critic_config.layers,
            feed_forward_width=scene_hidden,
            compute_dtype=self.entities.compute_dtype,
            readout_layers=critic_config.readout_layers,
            characters=self._character_names,
            shared_hidden=character_experts.shared_width if character_experts is not None else None,
            expert_hidden=character_experts.expert_width if character_experts is not None else None,
        )
        self._critic_configuration = critic_config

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
            prev_critic_proj_active = any(layer.frozen for layer in self.critic.projections)
            try:
                with super().frozen_weights():
                    yield
            finally:
                if not prev_critic_proj_active:
                    self.critic.clear_compute_weights(release=False, clear_blocks=False)
                self._restore_block_weights(self.critic.transformer.blocks, prev_critic, compute_dtype)

    def publish_compute_weights(
        self, scope: Literal["all", "critic", "training"] = "all", *, check_versions: bool = False,
    ) -> None:
        compute_dtype = self.entities.compute_dtype
        if scope == "critic":
            self.critic.publish_compute_weights(compute_dtype, check_versions=check_versions)
            return
        super().publish_compute_weights(scope, check_versions=check_versions)
        if scope == "all":
            self.critic.publish_compute_weights(compute_dtype, check_versions=check_versions)

    def clear_compute_weights(
        self, scope: Literal["all", "critic", "training"] = "all", *, release: bool = False,
    ) -> None:
        if scope == "critic":
            self.critic.clear_compute_weights(release=release)
            return
        super().clear_compute_weights(scope, release=release)
        if scope == "all":
            self.critic.clear_compute_weights(release=release)

    def load_weights(
        self, weights: Mapping[str, torch.Tensor] | Sequence[tuple[str, torch.Tensor]], *, strict: bool = True,
    ) -> Self:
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
        if self.successor_head._teacher is not None:
            self.successor_head._teacher.refresh_frozen_weights()
        return self

    def scene_ema_sources(self) -> dict[str, torch.Tensor]:
        """Borrow live encoder tensors to check the EMA layout without initializing a teacher."""
        return _SceneTeacher(self.entities, self.scene_encoder).weight_views()

    def scene_ema_views(self) -> dict[str, torch.Tensor]:
        """Borrow the teacher tensors for an immediate copy before the next EMA update."""
        teacher = self.successor_head.initialize_teacher(self.entities, self.scene_encoder, self.device)
        return teacher.weight_views()

    def scene_ema_parameters(self) -> dict[str, torch.Tensor]:
        return {key: value.clone() for key, value in self.scene_ema_views().items()}

    def load_scene_ema_parameters(self, weights: Mapping[str, torch.Tensor]) -> None:
        self.successor_head.initialize_teacher(self.entities, self.scene_encoder, self.device).load(
            weights, device=self.device,
        )

    @torch.no_grad()
    def advance_scene_ema(self, decay: float) -> None:
        self.successor_head.advance_ema(self.entities, self.scene_encoder, decay, self.device)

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
        critic_inputs: Sequence[CriticInputs] | None = None,
        critic_trunk_grad_scale: float = DEFAULT_CRITIC_TRUNK_GRAD_SCALE,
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
