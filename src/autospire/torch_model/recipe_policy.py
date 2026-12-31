"""Full training policy: SamplingPolicy plus privileged win-probability Critic."""

from __future__ import annotations

from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Any, Literal, Self

import numpy as np
import torch
from numpy.typing import NDArray

from autospire.config import (
    DEFAULT_CHARACTER_EXPERT_CHARACTERS,
    DEFAULT_NONCOMBAT_MAP_DEPTH,
    CharacterExpertsConfig,
    CriticConfig,
    SceneExpertsConfig,
)
from autospire.recipes import RecipeError
from autospire.representation.critic_inputs import CriticInputs
from autospire.representation.packing import (
    PackedActionBatch,
    PackedScenePlan,
    PreparedRecipeBatch,
    SlabFloat,
    SlabInteger,
    concat_prepared_recipe_batches,
    pack_actor_critic_batches,
    pack_decision_actions,
    pack_slab,
    plan_scene_gather,
)
from autospire.representation.planning import PlanningCounts, RecipeDecisionWork, decision_columns
from autospire.representation.recipe_steps import (
    PreparedRecipeDecision,
    RecipeStep,
    forced_recipe_action,
)
from autospire.training.batching import RecipeTrainingMemory
from autospire.training.rloo_math import TrainingBatchLosses, TrainingLossRequest
from kernels.actor import use_scene_kernels
from kernels.torch_device import ColumnTransfer, DeviceColumns, pack_indices_to_device
from kernels.torch_scene_attention import PackedSceneAttention

from .action_head import (
    RecipePolicyDecision,
    draw_key,
    score_packed_actions,
    uniform_from_key,
)
from .critic import (
    CriticHead,
    CriticOutput,
    PreparedCriticInputs,
    _CriticPlan,
    bind_critic_inputs,
    critic_from_prepared,
    critic_plan_slab_columns,
    plan_critic_batch,
    plan_critic_from_native,
)
from .frozen_weights import frozen_compute_weights
from .sampling_policy import PreparedRootBatch, SamplingPolicy, _rle_scene_slices
from .scene_encoder import PreparedScene

__all__ = [
    "PreparedCriticInputs",
    "PreparedRecipeDecision",
    "PreparedRootBatch",
    "PreparedTrainingBatch",
    "RecipePolicy",
    "RecipePolicyDecision",
    "RecipeStep",
    "SamplingPolicy",
    "draw_key",
    "forced_recipe_action",
    "uniform_from_key",
]

type _StepMetadata = tuple[RecipeStep, bool]


@dataclass(frozen=True, slots=True, eq=False)
class PreparedTrainingBatch:
    actor: tuple[int, ...]
    scene: PreparedScene | None
    plan: PackedScenePlan | None
    entities: PreparedRecipeBatch | None
    attention: PackedSceneAttention | None
    actions: PackedActionBatch | None
    transfer: ColumnTransfer | None
    root_indices: NDArray[np.int64] | None
    critic: _CriticPlan | None
    scene_slices: tuple[tuple[str, int, int], ...] = ()
    policy_scene_kinds: tuple[int, ...] | None = None
    policy_character_ids: tuple[int, ...] | None = None
    policy_exploration_styles: tuple[int, ...] | None = None
    uploaded: DeviceColumns | None = None
    policy_report: Any | None = None
    critic_report: Any | None = None

    def bind_device(self, device: torch.device) -> PreparedTrainingBatch:
        """Upload the single merged Actor + Critic + Report Pinned Slab once."""
        uploaded = self.uploaded
        if uploaded is None and self.transfer is not None:
            uploaded = self.transfer.bind(device)
        critic = self.critic
        if critic is not None and critic.uploaded is None:
            if uploaded is not None and critic.transfer is None:
                critic = replace(critic, uploaded=uploaded)
            elif critic.transfer is not None:
                critic = replace(critic, uploaded=critic.transfer.bind(device))
        if uploaded is self.uploaded and critic is self.critic:
            return self
        return replace(self, uploaded=uploaded, critic=critic)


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
        schedule: str = "A",
        critic: CriticConfig | None = None,
        critic_move_count: int = 0,
        character_experts: CharacterExpertsConfig | None = None,
        scene_experts: SceneExpertsConfig | None = None,
        noncombat_map_depth: int = DEFAULT_NONCOMBAT_MAP_DEPTH,
        logit_softcap: float | None = None,
        scene_logit_softcaps: Mapping[str, float] | None = None,
        group_logit_softcap: float | None = None,
        strategy_adapter_rank: int = 0,
        exploration_styles: int = 1,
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
            scene_experts=scene_experts,
            noncombat_map_depth=noncombat_map_depth,
            logit_softcap=logit_softcap,
            scene_logit_softcaps=scene_logit_softcaps,
            group_logit_softcap=group_logit_softcap,
            strategy_adapter_rank=strategy_adapter_rank,
            exploration_styles=exploration_styles,
            numeric_symbol_ids=numeric_symbol_ids,
        )
        critic_config = CriticConfig() if critic is None else critic
        scene_hidden = self._scene_feed_forward_width

        self.critic = CriticHead(
            width,
            critic_move_count,
            heads=heads,
            feed_forward_width=scene_hidden,
            compute_dtype=self.entities.compute_dtype,
            characters=self._character_names or DEFAULT_CHARACTER_EXPERT_CHARACTERS,
            exploration_styles=self.exploration_styles,
            config=critic_config,
        )
        self._critic_configuration = critic_config

    @contextmanager
    def frozen_weights(self, *, critic_only: bool = False) -> Generator[None]:
        """Use one immutable parameter snapshot across learner microbatches."""
        with torch.no_grad():
            if self._frozen_cache_valid:
                yield
                return
            if critic_only:
                with frozen_compute_weights((self.entities, self.critic), self.entities.compute_dtype):
                    yield
                return
            with super().frozen_weights():
                yield

    def publish_compute_weights(
        self, scope: Literal["all", "critic", "training"] = "all", *, check_versions: bool = False,
    ) -> None:
        if scope == "critic":
            self.critic.publish_compute_weights(self.entities.compute_dtype, check_versions=check_versions)
            return
        super().publish_compute_weights(scope, check_versions=check_versions)

    def clear_compute_weights(
        self, scope: Literal["all", "critic", "training"] = "all", *, release: bool = False,
    ) -> None:
        if scope == "critic":
            self.critic.clear_compute_weights(release=release)
            return
        super().clear_compute_weights(scope, release=release)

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
        return self

    def _training_plan(self, requests: Sequence[TrainingLossRequest[RecipeStep]]) -> list[_StepMetadata]:
        return [
            (steps[pos], policy)
            for steps, positions, flags in requests
            for pos, policy in zip(positions, flags, strict=True)
        ]

    def _critic_plan(
        self, steps: Sequence[RecipeStep], inputs: Sequence[CriticInputs],
        spans: Sequence[tuple[int, int]], *, entity_offset: int,
        exploration_styles: Sequence[int] | None = None,
        stage: bool = True,
    ) -> _CriticPlan:
        return plan_critic_batch(
            self.critic, steps, inputs, spans,
            entity_offset=entity_offset, device=self.device,
            exploration_styles=exploration_styles,
            stage=stage,
        )

    def plan_actor_critic_batch(
        self,
        batches: Sequence[Any],
        output_spans: Sequence[tuple[int, int]],
        *,
        characters: Sequence[str], scene_kinds: Sequence[int],
        ascensions: Sequence[int], acts: Sequence[int],
        exploration_styles: Sequence[int] | None = None,
    ) -> _CriticPlan:
        """Pure-CPU single-pass Rust Critic plan directly over PyActorBatches."""
        anchors, packed = pack_actor_critic_batches(
            batches, output_spans, entity_offset=self._entity_offset,
        )
        return plan_critic_from_native(
            self.critic,
            anchors,
            packed,
            device=self.device,
            characters=characters,
            ascensions=ascensions, acts=acts,
            scene_kinds=scene_kinds,
            exploration_styles=exploration_styles,
            stage=True,
        )

    @torch.no_grad()
    def evaluate_actor_critic_batch(
        self,
        plan: _CriticPlan,
        context: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate the frozen Critic head; returns (v_micro, v_macro) FP32 expected returns per decision."""
        prepared = self._bind_critic_inputs(plan, context, pre_normalized=True, stop_gradient=True)
        out = self._critic_from_prepared(prepared, stop_gradient=True)
        return self.critic.expected_value(out.value_logits), self.critic.expected_macro_value(out.macro_value_logits)

    @torch.no_grad()
    def _prepare_critic_inputs(
        self, steps: Sequence[RecipeStep], critic_inputs: Sequence[CriticInputs],
        *, exploration_styles: Sequence[int] | None = None,
    ) -> PreparedCriticInputs:
        """Offline/test fallback: compute normalized trunk rows and bind privileged inputs."""
        decisions = [
            step.prepared or self.prepare_decision(
                step.decision, layout=step.scene, encoding=step.encoding, character=step.character,
            )
            for step in steps
        ]
        pack, _, _ = self._scene_pack_encoded(decisions, None)
        output = self._scene_forward_packed(pack, count=len(decisions), online=False)
        plan = self._critic_plan(
            steps, critic_inputs, pack.output_spans, entity_offset=self._entity_offset,
            exploration_styles=exploration_styles,
        )
        return self._bind_critic_inputs(plan, output)

    def _bind_critic_inputs(
        self, plan: _CriticPlan, source: torch.Tensor, *,
        pre_normalized: bool = False,
        uploaded: DeviceColumns | None = None,
        stop_gradient: bool | None = None,
    ) -> PreparedCriticInputs:
        detach_trunk = self.critic.stop_gradient if stop_gradient is None else stop_gradient
        return bind_critic_inputs(
            plan, source, device=self.device, final_norm=self.scene.final_norm,
            entities=self.entities,
            pre_normalized=pre_normalized, uploaded=uploaded,
            stop_gradient=detach_trunk,
        )

    def _critic_from_prepared(
        self, prepared: PreparedCriticInputs, *, stop_gradient: bool | None = None,
    ) -> CriticOutput:
        return critic_from_prepared(
            self.critic, prepared, self.entities.embedding, stop_gradient=stop_gradient,
        )

    def _training_attention(self, plan: PackedScenePlan) -> PackedSceneAttention:
        return PackedSceneAttention.for_layout(
            plan.starts, head_width=self._head_width, dtype=self.entities.compute_dtype, device=self.device,
        ).prepare()

    def prepare_training_batch(
        self,
        requests: Sequence[TrainingLossRequest[RecipeStep]],
        *,
        critic_inputs: Sequence[CriticInputs] | None = None,
        exploration_styles: Sequence[int] | None = None,
        extra_integers: Sequence[SlabInteger] = (),
        extra_floats: Sequence[SlabFloat] = (),
        policy_report: Any | None = None,
        critic_report: Any | None = None,
    ) -> PreparedTrainingBatch:
        """Pure-CPU microbatch packing into one merged Pinned Slab (safe on background thread)."""
        device = self.device
        metadata = self._training_plan(requests)
        actor = tuple(
            i for i, (_, policy) in enumerate(metadata) if policy or critic_inputs is not None
        )
        if not actor:
            return PreparedTrainingBatch(
                (), None, None, None, None, None, None, None, None,
                policy_report=policy_report, critic_report=critic_report,
            )

        prepared_decisions: dict[int, PreparedRecipeDecision] = {}
        for i in actor:
            step = metadata[i][0]
            prepared_decisions[i] = step.prepared or self.prepare_decision(
                step.decision, layout=step.scene, encoding=step.encoding, character=step.character,
            )
        actor_items = tuple(prepared_decisions.values())
        actor_styles = (
            tuple(int(exploration_styles[i]) for i in actor)
            if exploration_styles is not None else None
        )

        layouts = [item.encoding for item in actor_items]
        scene = self.scene_encoder.prepare(layouts)
        characters = [self.resolve_character(item.character) for item in actor_items] if self.has_character_experts else None
        scene_names = [self.resolve_scene(item.scene_kind) for item in actor_items] if self.has_scene_experts else None
        plan = plan_scene_gather(
            layouts, scene.starts, characters=characters, scenes=scene_names,
            character_order=self._character_order or None,
            scene_order=self._scene_order or None,
        )
        scene_slices = (
            _rle_scene_slices(plan.output_spans, scene_names)
            if scene_names is not None else ()
        )
        attention = self._training_attention(plan)
        critic = None
        critic_integers: tuple[SlabInteger, ...] = ()
        critic_floats: tuple[SlabFloat, ...] = ()
        if critic_inputs is not None:
            critic = self._critic_plan(
                tuple(metadata[i][0] for i in actor), critic_inputs, plan.output_spans,
                entity_offset=self._entity_offset,
                exploration_styles=actor_styles,
                stage=False,
            )
            critic_integers, critic_floats = critic_plan_slab_columns(critic)

        policy_items: list[PreparedRecipeDecision] = []
        policy_key_spans: list[tuple[int, int]] = []
        policy_output_spans: list[tuple[int, int]] = []
        policy_ordinals: list[int] = []
        policy_char_ids: list[int] = []
        policy_styles: list[int] = []
        for pos, i in enumerate(actor):
            if metadata[i][1]:
                policy_items.append(prepared_decisions[i])
                policy_key_spans.append((scene.starts[pos], scene.starts[pos + 1]))
                policy_output_spans.append(plan.output_spans[pos])
                policy_ordinals.append(metadata[i][0].command_ordinal)
                policy_char_ids.append(self.character_adapter_index(prepared_decisions[i].character))
                policy_styles.append(0 if actor_styles is None else actor_styles[pos])
        actions = None
        root_indices: NDArray[np.int64] | None = None
        policy_scene_kinds: tuple[int, ...] | None = None
        policy_character_ids_t: tuple[int, ...] | None = None
        policy_exploration_styles_t: tuple[int, ...] | None = None
        if policy_items:
            policy_scene_kinds = tuple(item.scene_kind for item in policy_items)
            policy_character_ids_t = tuple(policy_char_ids)
            policy_exploration_styles_t = tuple(policy_styles)
            actions = pack_decision_actions(
                policy_items, policy_key_spans, policy_output_spans,
                entity_offset=self._entity_offset, scene_kinds=policy_scene_kinds,
            )
            ordinals = np.asarray(policy_ordinals, dtype=np.int64)
            starts = np.asarray(actions.root_starts, dtype=np.int64)
            if np.any((ordinals < 0) | (ordinals >= np.diff(starts))):
                raise RecipeError("Recipe command is outside the decision routes")
            root_indices = starts[:-1] + ordinals
        integers: tuple[SlabInteger, ...] = (
            scene.indices, plan.gather,
            actions.output_starts if actions is not None else None,
            actions.root_owners if actions is not None else None,
            actions.root_starts if actions is not None else None,
            actions.routes.packed if actions is not None else None,
            root_indices,
            actions.action_scene_kinds if actions is not None else None,
            actions.action_groups if actions is not None else None,
            actions.group_starts if actions is not None else None,
            *critic_integers,
            *extra_integers,
        )
        floats: tuple[SlabFloat, ...] = (
            scene.weights,
            *critic_floats,
            *extra_floats,
        )
        slab = pack_slab(
            device, integers, floats, rows=[item.entities.as_rows() for item in actor_items],
        )
        if slab is not None:
            transfer, entities_batch = slab.transfer, slab.recipes
            assert entities_batch is not None
        else:
            transfer = None
            entities_batch = concat_prepared_recipe_batches([item.entities for item in actor_items])

        return PreparedTrainingBatch(
            actor, scene, plan, entities_batch, attention, actions, transfer, root_indices, critic,
            scene_slices=scene_slices, policy_scene_kinds=policy_scene_kinds,
            policy_character_ids=policy_character_ids_t,
            policy_exploration_styles=policy_exploration_styles_t,
            policy_report=policy_report, critic_report=critic_report,
        )

    def training_batch_losses(
        self, requests: Sequence[TrainingLossRequest[RecipeStep]], *,
        critic_inputs: Sequence[CriticInputs] | None = None,
        prepared: PreparedTrainingBatch | None = None,
        policy_grad: bool = True,
        critic_trunk_grad: bool = True,
        compute_tail_barrier: bool = False,
        tail_uniform_mass: float = 0.02,
        compute_neutral_log_probs: bool = False,
    ) -> TrainingBatchLosses[torch.Tensor]:
        device = self.device
        batch = self.prepare_training_batch(requests, critic_inputs=critic_inputs) if prepared is None else prepared
        actor = batch.actor
        if not actor:
            empty = torch.empty(0, dtype=torch.float32, device=device)
            return TrainingBatchLosses(empty, empty)

        assert batch.scene is not None and batch.plan is not None and batch.entities is not None
        uploaded = (
            batch.uploaded
            if batch.uploaded is not None
            else (None if batch.transfer is None else batch.transfer.bind(device))
        )
        if device.type == "cuda" and torch.is_grad_enabled():
            if self.entities.compute_dtype != torch.bfloat16:
                raise RuntimeError(
                    f"CUDA training requires bfloat16 compute precision, got {self.entities.compute_dtype}",
                )
            if not use_scene_kernels(device):
                raise RuntimeError("CUDA training requires fused Triton scene kernels")
            if uploaded is None:
                raise RuntimeError("CUDA training requires a bound ColumnTransfer Pinned Slab")
        detach_critic_trunk = self.critic.stop_gradient or not critic_trunk_grad
        actor_grad = torch.is_grad_enabled() and policy_grad and batch.actions is not None
        trunk_grad = torch.is_grad_enabled() and (
            actor_grad or (batch.critic is not None and not detach_critic_trunk)
        )
        with torch.set_grad_enabled(trunk_grad):
            entities = self.entities.encode_prepared(batch.entities, uploaded)
            encoded_entities, _ = self.scene_encoder.encode_prepared(batch.scene, entities, uploaded)
            pack = self._gather_scene(
                batch.plan, encoded_entities, uploaded, batch.attention,
                pad=False, scene_slices=batch.scene_slices,
            )
            packed_output = self._scene_forward_packed(pack, count=len(actor), online=False)

        choice_counts: torch.Tensor | None = None
        shared_context: torch.Tensor | None = None
        tail_barrier: torch.Tensor | None = None
        raw_max_gap: torch.Tensor | None = None
        softcap_sat: torch.Tensor | None = None
        dead_option: torch.Tensor | None = None
        strat_multi_mask: torch.Tensor | None = None
        selected_neutral_lp: torch.Tensor | None = None
        if batch.actions is not None:
            assert batch.root_indices is not None and batch.policy_scene_kinds is not None
            with torch.set_grad_enabled(actor_grad):
                scores = score_packed_actions(
                    self.action_head,
                    batch.actions, device=device, compute_dtype=self.entities.compute_dtype, final_norm=self.scene.final_norm,
                    operation_embeddings=self.operation_embeddings, role_embeddings=self.role_embeddings,
                    scalar_weight=self.scalar_weight, position_weight=self.position_weight,
                    packed_keys=encoded_entities, packed_output=packed_output, compute_entropy=True, uploaded=uploaded,
                    scene_kinds=batch.policy_scene_kinds,
                    character_ids=batch.policy_character_ids,
                    exploration_styles=batch.policy_exploration_styles,
                    compute_tail_barrier=compute_tail_barrier,
                    tail_uniform_mass=tail_uniform_mass,
                    compute_neutral_log_probs=compute_neutral_log_probs,
                )
            if actor_grad or detach_critic_trunk:
                shared_context = scores.context
            if uploaded is not None:
                indices = uploaded[batch.root_indices]
                starts = scores.root_starts
                assert starts is not None
            else:
                indices, starts = pack_indices_to_device((batch.root_indices, batch.actions.root_starts), device)
                starts = starts.to(torch.int32)
            selected_lp = scores.log_probs.index_select(0, indices)
            if scores.neutral_log_probs is not None:
                selected_neutral_lp = scores.neutral_log_probs.index_select(0, indices)
            assert scores.entropies is not None
            entropy = scores.entropies
            choice_counts = starts.diff()
            tail_barrier = scores.tail_barrier
            raw_max_gap = scores.raw_max_gap
            softcap_sat = scores.softcap_sat
            dead_option = scores.dead_option
            strat_multi_mask = scores.strat_multi_mask
        else:
            selected_lp = entropy = torch.empty(0, dtype=torch.float32, device=device)

        critic_output: CriticOutput | None = None
        if batch.critic is not None:
            critic_source = shared_context if shared_context is not None else packed_output
            inputs = self._bind_critic_inputs(
                batch.critic, critic_source,
                pre_normalized=shared_context is not None,
                uploaded=uploaded if batch.critic.transfer is None else None,
                stop_gradient=detach_critic_trunk,
            )
            critic_output = self._critic_from_prepared(inputs, stop_gradient=detach_critic_trunk)

        return TrainingBatchLosses(
            selected_lp,
            entropy,
            critic_output,
            choice_counts,
            tail_barrier=tail_barrier,
            raw_max_gap=raw_max_gap,
            softcap_sat=softcap_sat,
            dead_option=dead_option,
            strat_multi_mask=strat_multi_mask,
            neutral_log_probs=selected_neutral_lp,
        )

    @torch.no_grad()
    def training_critic_values(
        self, requests: Sequence[TrainingLossRequest[RecipeStep]], *,
        critic_inputs: Sequence[CriticInputs],
        exploration_styles: Sequence[int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (v_micro, v_macro) FP32 HL-Gauss expected values per decision in request order."""
        steps = [steps[position] for steps, positions, _ in requests for position in positions]
        if not steps:
            empty = torch.empty((0,), dtype=torch.float32, device=self.device)
            return empty, empty
        inputs = self._prepare_critic_inputs(steps, critic_inputs, exploration_styles=exploration_styles)
        out = self._critic_from_prepared(inputs, stop_gradient=True)
        return self.critic.expected_value(out.value_logits), self.critic.expected_macro_value(out.macro_value_logits)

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
            scene_hidden=scene_hidden, scene_compute_bytes=self.entities.compute_dtype.itemsize,
            critic_layers=critic.layers,
            critic_feed_forward=critic_hidden,
            triton_attention=triton_attention,
        )

    def training_memory_columns(
        self,
        records: Sequence[PlanningCounts[int] | tuple[int, int]] | NDArray[np.int32] | NDArray[np.int64],
        policy: NDArray[np.bool_],
    ) -> NDArray[np.int64]:
        return decision_columns(records, policy, width=self.entities.width)

    def training_memory_work(
        self, steps: Sequence[RecipeStep], *, include_policy: Sequence[bool],
    ) -> tuple[RecipeDecisionWork, ...]:
        columns = self.training_memory_columns(
            [step.planning for step in steps], np.asarray(include_policy, dtype=np.bool_),
        )
        return tuple(RecipeDecisionWork(*row) for row in columns.T.tolist())
