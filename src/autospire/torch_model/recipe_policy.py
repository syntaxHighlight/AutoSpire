"""V8 full training policy: SamplingPolicy plus privileged dual-timescale HL-Gauss Critic."""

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
    ModelConfig,
)
from autospire.recipes import RecipeError
from autospire.representation.critic_inputs import CriticInputs
from autospire.representation.critic_packing import pack_actor_critic_batches
from autospire.representation.packing import SlabFloat, SlabInteger, pack_slab
from autospire.representation.planning import PlanningCounts, RecipeDecisionWork, decision_columns
from autospire.representation.recipe_steps import (
    PreparedRecipeDecision,
    RecipeStep,
    forced_recipe_action,
)
from autospire.representation.scene_schema import OPERATIONS, ROLES
from autospire.representation.v8_packing import PackedV8Batch, pack_v8_decisions
from autospire.training.batching import RecipeTrainingMemory
from autospire.training.rloo_math import TrainingBatchLosses, TrainingLossRequest
from kernels.dispatch import use_scene_kernels
from kernels.torch_device import ColumnTransfer, DeviceColumns
from kernels.torch_scene_attention import PackedSceneAttention

from .action_head import RecipePolicyDecision, draw_key, uniform_from_key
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
from .frozen_weights import (
    clear_compute_weights,
    frozen_compute_weights,
    publish_compute_weights,
)
from .sampling_policy import PolicyArchitectureSpec, SamplingPolicy, bind_v8_batch, v8_slab_columns

__all__ = [
    "PreparedCriticInputs",
    "PreparedRecipeDecision",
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
    packed: PackedV8Batch | None
    attention: PackedSceneAttention | None
    transfer: ColumnTransfer | None
    critic: _CriticPlan | None
    policy_inv_order: tuple[int, ...] | None = None
    uploaded: DeviceColumns | None = None
    policy_report: Any | None = None
    critic_report: Any | None = None

    def bind_device(self, device: torch.device) -> PreparedTrainingBatch:
        """Upload the single merged V8 Actor + Critic + Report Pinned Slab once."""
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
        table_size: int = 0,
        width: int = 0,
        *,
        spec: PolicyArchitectureSpec | None = None,
        operations: Sequence[str] = OPERATIONS,
        roles: Sequence[str] = ROLES,
        compute_dtype: torch.dtype | str = torch.float32,
        heads: int = 1,
        schedule: str = "A",
        critic: CriticConfig | None = None,
        critic_move_count: int = 0,
        character_experts: CharacterExpertsConfig | None = None,
        noncombat_map_depth: int = DEFAULT_NONCOMBAT_MAP_DEPTH,
        logit_softcap: float | None = None,
        scene_logit_softcaps: Mapping[str, float] | None = None,
        group_logit_softcap: float | None = None,
        numeric_symbol_ids: Sequence[int] | None = None,
    ) -> None:
        if spec is not None:
            super().__init__(spec=spec)
        else:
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
                scene_logit_softcaps=scene_logit_softcaps,
                group_logit_softcap=group_logit_softcap,
                numeric_symbol_ids=numeric_symbol_ids,
            )
        critic_config = CriticConfig() if critic is None else critic
        scene_hidden = self._scene_feed_forward_width

        self.critic = CriticHead(
            self._spec.width,
            critic_move_count,
            heads=self._spec.heads,
            feed_forward_width=scene_hidden,
            compute_dtype=self.entities.compute_dtype,
            characters=self._character_names or DEFAULT_CHARACTER_EXPERT_CHARACTERS,
            config=critic_config,
        )
        self._critic_configuration = critic_config
        self._critic_torch_compiled = False

    @classmethod
    def from_spec(
        cls,
        spec: PolicyArchitectureSpec,
        *,
        configuration: ModelConfig | None = None,
        device: torch.device | str | None = None,
        critic: CriticConfig | None = None,
        critic_move_count: int = 0,
    ) -> Self:
        model = cls(spec=spec, critic=critic, critic_move_count=critic_move_count)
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
        critic_move_count: int = 0,
    ) -> Self:
        spec = PolicyArchitectureSpec.from_config(
            table_size, config, numeric_symbol_ids=numeric_symbol_ids,
        )
        return cls.from_spec(
            spec,
            configuration=config,
            device=device,
            critic=config.critic,
            critic_move_count=critic_move_count,
        )

    def enable_torch_compile(self, *, include_critic: bool = True) -> bool:
        """Compile dense CUDA heads for both Actor/Learner and optionally Critic readout."""
        compiled = super().enable_torch_compile()
        if compiled and include_critic and not self._critic_torch_compiled:
            self.critic._readout_tail = torch.compile(self.critic._readout_tail, dynamic=True)  # type: ignore[method-assign]
            self._critic_torch_compiled = True
        return compiled

    @contextmanager
    def frozen_weights(self, *, critic_only: bool = False) -> Generator[None]:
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
            publish_compute_weights(self.critic, self.entities.compute_dtype, check_versions=check_versions)
            return
        super().publish_compute_weights(scope, check_versions=check_versions)

    def clear_compute_weights(
        self, scope: Literal["all", "critic", "training"] = "all", *, release: bool = False,
    ) -> None:
        if scope == "critic":
            clear_compute_weights(self.critic, release=release)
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
        stage: bool = True,
    ) -> _CriticPlan:
        return plan_critic_batch(
            self.critic, steps, inputs, spans,
            entity_offset=entity_offset, device=self.device,
            stage=stage,
        )

    def plan_actor_critic_batch(
        self,
        batches: Sequence[Any],
        output_spans: Sequence[tuple[int, int]],
        *,
        characters: Sequence[str], scene_kinds: Sequence[int],
        ascensions: Sequence[int], acts: Sequence[int],
        keep_mask: Sequence[bool] | None = None,
    ) -> _CriticPlan:
        anchors, packed = pack_actor_critic_batches(
            batches, output_spans, entity_offset=self._entity_offset, keep_mask=keep_mask,
        )
        return plan_critic_from_native(
            self.critic,
            anchors,
            packed,
            device=self.device,
            characters=characters,
            ascensions=ascensions, acts=acts,
            scene_kinds=scene_kinds,
            stage=True,
        )

    @torch.no_grad()
    def evaluate_actor_critic_batch(
        self,
        plan: _CriticPlan,
        context: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        prepared = self._bind_critic_inputs(plan, context, pre_normalized=True, stop_gradient=True)
        return self.critic.forward_values_only(
            prepared.batch,
            prepared.packed_visible,
            None,
            prepared.room_hidden,
            self.entities.embedding,
            enemy_indices=prepared.enemy_indices,
            room_visible_src=prepared.room_visible_src,
            room_order=prepared.room_order,
            packed_hidden_map_anchors=prepared.hidden_map_nodes,
            stop_gradient=True,
        )

    @torch.no_grad()
    def _prepare_critic_inputs(
        self, steps: Sequence[RecipeStep], critic_inputs: Sequence[CriticInputs],
    ) -> PreparedCriticInputs:
        characters = [self.resolve_character(st.character) for st in steps] if self.has_character_experts else None
        packed, order = pack_v8_decisions(
            steps,
            [False] * len(steps),
            characters=characters,
            character_order=self._character_order or None,
            noncombat_map_depth=self.noncombat_map_depth,
            numeric_symbol_set=self._numeric_symbol_set,
        )
        ints, i32s, floats = v8_slab_columns(packed)
        transfer = pack_slab(self.device, ints, floats, int32s=i32s)
        uploaded = None if transfer is None else transfer.bind(self.device)
        dev = bind_v8_batch(packed, self.device, uploaded)
        output = self._forward_v8_backbone(
            dev, packed.token_starts, packed.character_slices, online=False, normalize=True,
        )
        inv = [0] * len(order)
        for pi, oi in enumerate(order):
            inv[oi] = pi
        orig_spans = tuple(packed.output_spans[inv[i]] for i in range(len(steps)))
        plan = self._critic_plan(
            steps, critic_inputs, orig_spans, entity_offset=self._entity_offset,
        )
        return self._bind_critic_inputs(plan, output, pre_normalized=True)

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

    def _training_attention(self, starts: tuple[int, ...]) -> PackedSceneAttention:
        return PackedSceneAttention.for_layout(
            starts, head_width=self._head_width, dtype=self.entities.compute_dtype, device=self.device,
        ).prepare()

    def prepare_training_batch(
        self,
        requests: Sequence[TrainingLossRequest[RecipeStep]],
        *,
        critic_inputs: Sequence[CriticInputs] | None = None,
        fork_ordinals: NDArray[np.int32] | None = None,
        extra_integers: Sequence[SlabInteger] = (),
        extra_int32s: Sequence[NDArray[np.int32] | None] = (),
        extra_floats: Sequence[SlabFloat] = (),
        policy_report: Any | None = None,
        critic_report: Any | None = None,
    ) -> PreparedTrainingBatch:
        """Pure-CPU V8 rectangular microbatch packing into ONE merged Pinned Slab."""
        device = self.device
        metadata = self._training_plan(requests)
        actor = tuple(
            i for i, (_, policy) in enumerate(metadata) if policy or critic_inputs is not None
        )
        if not actor:
            return PreparedTrainingBatch(
                (), None, None, None, None,
                policy_report=policy_report, critic_report=critic_report,
            )

        actor_steps = tuple(metadata[i][0] for i in actor)
        policy_flags = [metadata[i][1] for i in actor]
        chosen_ordinals = [metadata[i][0].command_ordinal for i in actor]
        characters = (
            [self.resolve_character(st.character) for st in actor_steps]
            if self.has_character_experts
            else None
        )

        owner_tag_perms = (
            [st.owner_tag_perm for st in actor_steps]
            if any(st.owner_tag_perm is not None for st in actor_steps)
            else None
        )
        packed, order = pack_v8_decisions(
            actor_steps,
            policy_flags,
            characters=characters,
            character_order=self._character_order or None,
            chosen_ordinals=chosen_ordinals,
            fork_ordinals=fork_ordinals,
            noncombat_map_depth=self.noncombat_map_depth,
            numeric_symbol_set=self._numeric_symbol_set,
            owner_tag_perms=owner_tag_perms,
        )

        # Validate chosen ordinals against packed valid actions.
        if packed.policy_count > 0 and packed.chosen_ordinals is not None:
            for p_i, ord_val in enumerate(packed.chosen_ordinals.tolist()):
                if ord_val < 0 or ord_val >= packed.k_max or packed.action_groups[p_i, ord_val] < 0:
                    raise RecipeError("Recipe command is outside the decision routes")
        if packed.policy_count > 0 and packed.fork_ordinals is not None:
            fo = packed.fork_ordinals
            valid_fo = fo >= 0
            if bool(np.any(valid_fo)):
                rows, cols = np.nonzero(valid_fo)
                ords = fo[rows, cols]
                if bool(np.any(ords >= packed.k_max)) or bool(np.any(packed.action_groups[rows, ords] < 0)):
                    raise RecipeError("Fork command ordinal is outside the decision routes")

        is_identity_order = all(order[i] == i for i in range(len(order)))
        policy_inv_order: tuple[int, ...] | None = None
        if not is_identity_order:
            inv = [0] * len(order)
            for pi, oi in enumerate(order):
                inv[oi] = pi
            orig_spans = tuple(packed.output_spans[inv[i]] for i in range(len(actor_steps)))
            packed_pol_orig_indices = [oi for oi in order if policy_flags[oi]]
            orig_pol_indices = [i for i, f in enumerate(policy_flags) if f]
            pos_in_packed = {oi: p for p, oi in enumerate(packed_pol_orig_indices)}
            policy_inv_order = tuple(pos_in_packed[oi] for oi in orig_pol_indices)
        else:
            orig_spans = packed.output_spans

        attention = self._training_attention(packed.token_starts)
        critic = None
        critic_integers: tuple[SlabInteger, ...] = ()
        critic_floats: tuple[SlabFloat, ...] = ()
        if critic_inputs is not None:
            critic = self._critic_plan(
                actor_steps, critic_inputs, orig_spans,
                entity_offset=self._entity_offset,
                stage=False,
            )
            critic_integers, critic_floats = critic_plan_slab_columns(critic)

        v8_ints, v8_i32s, v8_floats = v8_slab_columns(packed)
        if extra_int32s:
            v8_i32_ids = {id(col) for col in v8_i32s if col is not None}
            dedup_extra_i32s = tuple(col for col in extra_int32s if col is not None and id(col) not in v8_i32_ids)
            int32s: tuple[NDArray[np.int32] | None, ...] = (*v8_i32s, *dedup_extra_i32s)
        else:
            int32s = v8_i32s
        integers: tuple[SlabInteger, ...] = (*v8_ints, *critic_integers, *extra_integers)
        floats: tuple[SlabFloat, ...] = (*v8_floats, *critic_floats, *extra_floats)
        transfer = pack_slab(device, integers, floats, int32s=int32s)

        return PreparedTrainingBatch(
            actor,
            packed,
            attention,
            transfer,
            critic,
            policy_inv_order=policy_inv_order,
            policy_report=policy_report,
            critic_report=critic_report,
        )

    def training_batch_losses(
        self, requests: Sequence[TrainingLossRequest[RecipeStep]], *,
        critic_inputs: Sequence[CriticInputs] | None = None,
        fork_ordinals: NDArray[np.int32] | None = None,
        prepared: PreparedTrainingBatch | None = None,
        policy_grad: bool = True,
        critic_trunk_grad: bool = True,
        compute_entropy: bool = True,
        compute_tail_barrier: bool = False,
        tail_uniform_mass: float = 0.02,
    ) -> TrainingBatchLosses[torch.Tensor]:
        device = self.device
        batch = (
            self.prepare_training_batch(
                requests, critic_inputs=critic_inputs, fork_ordinals=fork_ordinals,
            )
            if prepared is None
            else prepared
        )
        if not batch.actor or batch.packed is None:
            empty = torch.empty(0, dtype=torch.float32, device=device)
            return TrainingBatchLosses(empty, empty)

        packed = batch.packed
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

        dev = bind_v8_batch(packed, device, uploaded)
        detach_critic_trunk = self.critic.stop_gradient or not critic_trunk_grad
        actor_grad = torch.is_grad_enabled() and policy_grad and packed.policy_count > 0
        trunk_grad = torch.is_grad_enabled() and (
            actor_grad or (batch.critic is not None and not detach_critic_trunk)
        )
        with torch.set_grad_enabled(trunk_grad):
            context = self._forward_v8_backbone(
                dev, packed.token_starts, packed.character_slices, attention=batch.attention, online=False, normalize=True,
            )

        choice_counts: torch.Tensor | None = None
        tail_barrier: torch.Tensor | None = None
        raw_max_gap: torch.Tensor | None = None
        softcap_sat: torch.Tensor | None = None
        dead_option: torch.Tensor | None = None
        strat_multi_mask: torch.Tensor | None = None
        all_log_probs: torch.Tensor | None = None
        fork_log_probs: torch.Tensor | None = None

        if packed.policy_count > 0:
            with torch.set_grad_enabled(actor_grad):
                scored = self._score_v8_actions(
                    context,
                    packed,
                    dev,
                    policy_inv_order=batch.policy_inv_order,
                    compute_entropy=compute_entropy,
                    compute_tail_barrier=compute_tail_barrier,
                    tail_uniform_mass=tail_uniform_mass,
                )
            selected_lp = scored.selected_log_probs
            all_log_probs = scored.all_log_probs
            fork_log_probs = scored.fork_log_probs
            entropy = scored.entropy
            choice_counts = scored.choice_counts
            tail_barrier = scored.tail_barrier
            raw_max_gap = scored.raw_max_gap
            softcap_sat = scored.softcap_sat
            dead_option = scored.dead_option
            strat_multi_mask = scored.strat_multi_mask
        else:
            selected_lp = entropy = torch.empty(0, dtype=torch.float32, device=device)

        critic_output: CriticOutput | None = None
        if batch.critic is not None:
            inputs = self._bind_critic_inputs(
                batch.critic, context,
                pre_normalized=True,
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
            all_log_probs=all_log_probs,
            fork_log_probs=fork_log_probs,
        )

    @torch.no_grad()
    def training_critic_values(
        self, requests: Sequence[TrainingLossRequest[RecipeStep]], *,
        critic_inputs: Sequence[CriticInputs],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        steps = [steps[position] for steps, positions, _ in requests for position in positions]
        if not steps:
            empty = torch.empty((0,), dtype=torch.float32, device=self.device)
            return empty, empty
        inputs = self._prepare_critic_inputs(steps, critic_inputs)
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
