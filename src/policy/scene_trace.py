"""Action-supervised scene summaries and causal full-history policy."""

import json
import math
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field, fields, replace
from functools import cached_property, partial
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from encoding.arrays import ArraySceneInput
from encoding.compilation import compile_training_function
from encoding.map_input import (
    CachedMapInput,
    MapVersion,
    PreparedMapInput,
    prepare_cached_map_input,
    prepare_map_input,
    scene_map_input,
)
from encoding.owner_layout import prepare_owner_layout
from encoding.prepared import PreparedSceneInput
from encoding.scene_encoder import SceneInputEncoder, SceneVectors, scene_entity_width
from encoding.scene_input import SceneInput, SceneInputAdapter, SceneRecord
from encoding.tensors import Vocabulary
from game.action_structure import ActionStructure, DemonstrationPath
from game.actions import ActionSpace
from game.observation import Observation, ProtocolError
from policy.action_diagnostics import action_head_collapse_counts
from policy.action_numerics import action_cross_entropy, action_log_softmax
from policy.complete_action import (
    ActionRole,
    CompleteAction,
    CompleteActionEncoder,
    ConditionalActionHead,
    action_role,
)
from policy.contracts import SYMBOLS, ActionScores, schema_fingerprint
from policy.crystal import CrystalEncoder, CrystalHead, CrystalLayout, prepare_crystal
from policy.discrete_flow import FLOW_CONTRACT, CurrentActionEncoder, FlowActionHead
from policy.flow_policy import (
    DecisionFeatures,
    FlowSupervision,
    flow_endpoint_logits,
    flow_layouts,
    flow_supervision,
)
from policy.gdn2_trace import GDN2TraceBackbone
from policy.greedy import greedy_argmax
from policy.packed_trace import pack_trace_rows
from policy.query_buckets import QueryBucket, QueryScores, ScoreRow
from policy.returns import trajectory_returns, trajectory_rewards
from policy.scene_banks import SceneObjectBank
from policy.tensor_batching import _pad_batch_rows, _pad_rows
from policy.trace_backbone import TraceBackbone, TraceState, trace_backbone_config
from policy.value import ValueHead, ValuePrediction, ValueTransition, terminal_result
from policy.value_buckets import ValueBucket

# These are batching budgets, not limits on an individual legal scene. A scene
# that exceeds either budget is encoded alone under the existing entity limit.
_SCENE_BATCH_SIZE = 32
_SCENE_BATCH_ENTITY_SLOTS = 8192
# Keep typical 128–256-token Scenes together: the former 256K-cell budget
# reduced 256-token, four-head Scenes to singleton GPU launches. The bound
# covers 16 MiB of FP32 relation bias, while the field-slot bound still applies.
_SCENE_BATCH_ATTENTION_CELLS = 4194304

type _QueryLogits = Callable[[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor,
                             Tensor, Tensor, tuple[bool, bool]], Tensor]


def scene_reference_table(scene: SceneInput) -> tuple[str, ...]:
    """Scene's observation-local pointer layout, before any batch padding."""
    attached: list[str] = []

    def collect(record: SceneRecord) -> None:
        for child in record.attachments:
            attached.append(child.entity.ref)
            collect(child)

    for record in scene.records:
        collect(record)
    refs = tuple(record.entity.ref for record in (*scene.records, *scene.map_block.records))
    result = refs + tuple(attached)
    if len(result) != len(set(result)) or set(result) & set(SYMBOLS):
        raise ProtocolError('scene reference conflicts with action token identity')
    return result


def _scene_batch_width(entities: int, size: int, *, summary_tokens: int, heads: int,
                       entity_slots: int, attention_cells: int) -> int:
    width = scene_entity_width(entities, summary_tokens)
    tokens = width + summary_tokens
    if size == 1 and (width > entity_slots or heads * tokens * tokens > attention_cells):
        # A legal oversized singleton remains intact without extra bucket work.
        return entities
    return width


def _scene_batches(scenes: Sequence[SceneInput | ArraySceneInput], *, summary_tokens: int = 1,
                   heads: int = 1, max_scenes: int | None = None,
                   entity_slots: int | None = None,
                   attention_cells: int | None = None,
                   counts: Sequence[int] | None = None
                   ) -> tuple[tuple[int, ...], ...]:
    """Greedily bound actual field slots and full Scene attention cells."""
    if not scenes:
        return ()
    max_scenes = _SCENE_BATCH_SIZE if max_scenes is None else max_scenes
    entity_slots = (_SCENE_BATCH_ENTITY_SLOTS if entity_slots is None else entity_slots)
    attention_cells = (_SCENE_BATCH_ATTENTION_CELLS if attention_cells is None
                       else attention_cells)
    counts = list(counts) if counts is not None else [len(scene.references) if isinstance(scene, ArraySceneInput)
              else len(scene.all_entities) for scene in scenes]
    order = sorted(range(len(scenes)), key=counts.__getitem__)
    batches: list[tuple[int, ...]] = []
    batch: list[int] = []
    largest = 0

    def fits(size: int, maximum: int) -> bool:
        width = _scene_batch_width(maximum, size, summary_tokens=summary_tokens, heads=heads,
                                  entity_slots=entity_slots, attention_cells=attention_cells)
        tokens = width + summary_tokens
        return (size <= max_scenes and size * width <= entity_slots
                and size * heads * tokens * tokens <= attention_cells)

    for index in order:
        candidate_max = max(largest, counts[index])
        if batch and not fits(len(batch) + 1, candidate_max):
            batches.append(tuple(batch))
            batch = []
            largest = 0
            candidate_max = counts[index]
        if not batch and not fits(1, candidate_max):
            # An oversized scene remains intact and runs by itself.
            batches.append((index,))
            continue
        batch.append(index)
        largest = candidate_max
    if batch:
        batches.append(tuple(batch))
    return tuple(batches)


@dataclass(frozen=True)
class _EncodedScene:
    summary: Tensor
    maps: Tensor
    object_bank: SceneObjectBank
    object_index: int
    references: tuple[str, ...]


@dataclass(frozen=True)
class SceneTraceConfig:
    vocabulary: Vocabulary
    dimension: int = 128
    heads: int = 4
    scene_layers: int = 2
    trace_layers: int = 4
    summary_tokens: int = 2
    max_entities: int = 4096
    max_action_tokens: int = 512
    max_trace_tokens: int = 32768
    scene_loops: int = 1
    trace_loops: int = 2
    trace_heads: int | None = 8
    trace_width: int = 0
    field_dimension: int = 0
    identity_embedding_dim: int = 8
    category_embedding_dim: int = 8
    number_embedding_dim: int = 8
    attribute_dimension: int = 32
    crystal_channels: int = 4
    scene_ffn_dimension: int = 0
    trace_ffn_dimension: int = 0
    action_head_dimension: int = 0
    action_heads: int = 0
    value_head_dimension: int = 0
    trace_backend: str = 'sdpa'
    gdn2_heads: int = 8
    gdn2_key_dimension: int = 32
    gdn2_value_dimension: int = 32
    gdn2_chunk_size: int = 32
    action_mode: str = 'autoregressive'
    flow_layers: int = 2
    flow_steps: int = 16
    flow_beam_width: int = 8
    flow_schedule: str = 'linear'

    def __post_init__(self) -> None:
        positive = ('dimension', 'heads', 'scene_layers', 'trace_layers', 'summary_tokens',
                    'max_entities', 'max_action_tokens', 'max_trace_tokens', 'scene_loops',
                    'trace_loops', 'crystal_channels', 'gdn2_heads', 'gdn2_key_dimension',
                    'gdn2_value_dimension', 'gdn2_chunk_size', 'identity_embedding_dim',
                    'category_embedding_dim', 'number_embedding_dim', 'attribute_dimension')
        if any(type(getattr(self, k)) is not int or getattr(self, k) < 1 for k in positive):
            raise ProtocolError('positive integer Scene/Trace configuration required')
        if self.trace_heads is not None and (type(self.trace_heads) is not int or self.trace_heads < 1):
            raise ProtocolError('positive integer Trace heads required')
        if any(type(v) is not int or v < 0 for v in (
            self.scene_ffn_dimension, self.trace_ffn_dimension,
        )):
            raise ProtocolError('nonnegative integer FFN dimensions required')
        if type(self.trace_width) is not int or self.trace_width < 0:
            raise ProtocolError('trace_width must be a nonnegative integer')
        if type(self.field_dimension) is not int or self.field_dimension < 0:
            raise ProtocolError('field_dimension must be nonnegative')
        for name in ('action_head_dimension', 'value_head_dimension', 'action_heads'):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ProtocolError(f'{name} must be a nonnegative integer')
        if self.dimension % self.heads:
            raise ProtocolError('dimension must be divisible by heads')
        if self.trace_backend == 'sdpa' and self.trace_dimension % self.effective_trace_heads:
            raise ProtocolError('Trace dimension must be divisible by Trace heads')
        if self.effective_action_head_dimension % self.effective_action_heads:
            raise ProtocolError('Action head dimension must be divisible by Action heads')
        if self.trace_backend not in ('sdpa', 'gdn2'):
            raise ProtocolError('Trace backend must be sdpa or gdn2')
        if self.trace_backend == 'sdpa' and (self.trace_dimension // self.effective_trace_heads) % 2:
            raise ProtocolError('Trace attention head dimension must be even for RoPE')
        if self.action_mode not in ('autoregressive', 'flow'):
            raise ProtocolError('action mode must be autoregressive or flow')
        if any(type(value) is not int or value < 1 for value in (
                self.flow_layers, self.flow_steps, self.flow_beam_width)):
            raise ProtocolError('Flow layers, steps and beam width must be positive integers')
        if self.flow_schedule != 'linear':
            raise ProtocolError('Flow schedule must be linear')

    @property
    def trace_dimension(self) -> int:
        return self.trace_width or self.dimension * self.summary_tokens

    @property
    def effective_trace_heads(self) -> int:
        return self.heads if self.trace_heads is None else self.trace_heads

    @property
    def effective_action_head_dimension(self) -> int:
        return self.action_head_dimension or self.trace_dimension

    @property
    def effective_action_heads(self) -> int:
        return self.action_heads or self.effective_trace_heads

    @property
    def effective_value_head_dimension(self) -> int:
        return self.value_head_dimension or self.trace_dimension

    def trace_metadata(self) -> dict[str, str | int | float | bool]:
        return trace_backbone_config(
            self.trace_backend, heads=self.gdn2_heads, key_dimension=self.gdn2_key_dimension,
            value_dimension=self.gdn2_value_dimension, chunk_size=self.gdn2_chunk_size)

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        # Preserve the identity of models saved before query heads were independent.
        if self.effective_action_heads == self.effective_trace_heads:
            result.pop('action_heads')
        return result


@dataclass(frozen=True)
class TraceStep:
    observation: Observation
    space: ActionSpace
    action: tuple[str, ...] | None = None
    structure: ActionStructure | None = None
    demonstration: DemonstrationPath | None = None
    reference_table: tuple[str, ...] | None = None
    scene: SceneInput | None = None
    prepared: PreparedSceneInput | None = None
    terminal_outcome: float | None = None


@dataclass(frozen=True)
class ArrayTraceStep:
    """Validated training input, independent of Observation and scene trees."""

    space: ActionSpace
    action: tuple[str, ...] | None
    structure: ActionStructure
    demonstration: DemonstrationPath | None
    reference_table: tuple[str, ...]
    array_scene: ArraySceneInput
    map_version: str | None
    terminal_outcome: float | None = None
    prepared_map: PreparedMapInput | None = field(default=None, compare=False, repr=False)
    cached_map: CachedMapInput | None = field(default=None, compare=False, repr=False)


PolicyStep = TraceStep | ArrayTraceStep


def prepare_array_trajectory(steps: Sequence[ArrayTraceStep], vocabulary: Vocabulary
                             ) -> tuple[ArrayTraceStep, ...]:
    """Prepare deterministic map layouts at the input boundary, before autograd.

    Keep original arrays so sliced/reordered trajectories and online prefixes can
    safely choose a different preceding map. No learned tensor is cached here.
    """
    previous: MapVersion | None = None
    result = []
    for step in steps:
        if step.space.terminal:
            result.append(step)
            continue
        prepared = (prepare_cached_map_input(step.cached_map, previous)
                    if step.cached_map is not None else
                    prepare_map_input(step.array_scene, vocabulary, previous,
                                      required_refs=step.structure.references))
        result.append(replace(step, prepared_map=prepared))
        previous = prepared.version
    return tuple(result)


def _prepare_trace_step(step: TraceStep, scene: SceneInput) -> TraceStep:
    """Bind legacy inputs once, preserving their existing validation boundary."""
    structure = step.space.structure
    if step.structure is not None:
        if step.structure != structure:
            raise ProtocolError('preprocessed action structure does not match observation')
        structure = step.structure
    refs = scene_reference_table(scene)
    if step.reference_table is not None and step.reference_table != refs:
        raise ProtocolError('preprocessed reference table does not match scene layout')
    available_refs = set(refs)
    if any(ref not in available_refs for ref in structure.references):
        raise ProtocolError('legal option lacks an encoded entity')
    demonstration = None
    if step.action is not None and not step.space.terminal:
        if (step.demonstration is not None and
                step.demonstration.structure is structure and
                step.demonstration.tokens == step.action):
            demonstration = step.demonstration
        else:
            demonstration = structure.align_demonstration(step.action)
    if step.demonstration is not None and step.demonstration != demonstration:
        raise ProtocolError('preprocessed demonstration does not match action')
    return replace(step, structure=structure, demonstration=demonstration,
                   reference_table=refs, scene=scene)


def array_trace_step(step: TraceStep, vocabulary: Vocabulary) -> ArrayTraceStep:
    """Bind arrays to the requested vocabulary, reusing prepared IDs only if matching."""
    if step.prepared is not None and step.scene is None:
        raise ProtocolError('prepared model input requires its scene')
    scene = step.scene if step.scene is not None else SceneInputAdapter().encode(step.observation)
    bound = _prepare_trace_step(step, scene)
    if (step.prepared is not None and
            step.prepared.vocabulary_fingerprint == vocabulary.fingerprint()):
        arrays = ArraySceneInput.from_prepared(scene, step.prepared)
    else:
        arrays = ArraySceneInput.from_scene(scene, vocabulary)
    assert bound.structure is not None and bound.reference_table is not None
    return ArrayTraceStep(bound.space, bound.action, bound.structure, bound.demonstration,
                          bound.reference_table, arrays, _map_version(step.observation), step.terminal_outcome)


@dataclass(frozen=True)
class TraceMemory:
    trajectories: tuple[tuple[PolicyStep, ...], ...]
    maps: tuple[Tensor, ...]
    summaries: Tensor
    scene_indices: tuple[tuple[int, ...], ...]
    objects: Sequence[Tensor]
    references: tuple[tuple[str, ...], ...]
    scene_types: tuple[str, ...] | None = None
    map_versions: tuple[MapVersion | None, ...] = ()
    crystals: tuple[CrystalLayout | None, ...] = ()

    @cached_property
    def object_bank(self) -> SceneObjectBank:
        return self.objects if isinstance(self.objects, SceneObjectBank) else (
            SceneObjectBank.from_rows(self.objects, self.summaries))

    @cached_property
    def _summary_rows(self) -> tuple[Tensor, ...]:
        # A shared unbind joins all row gradients once, rather than scattering
        # every Scene lookup into a separate full-summary gradient tensor.
        # A first read under no_grad/inference_mode must not cache disconnected
        # views of an otherwise differentiable memory for a later training read.
        with torch.inference_mode(False), torch.set_grad_enabled(self.summaries.requires_grad):
            return self.summaries.unbind(0)

    @cached_property
    def token_indices(self) -> tuple[dict[str, int], ...]:
        symbols = {token: i for i, token in enumerate(SYMBOLS)}
        return tuple({**symbols, **{ref: len(SYMBOLS) + i for i, ref in enumerate(refs)}}
                     for refs in self.references)

    def prefix(self, trajectory: int, steps: int) -> 'TraceMemory':
        result = replace(self, trajectories=(self.trajectories[trajectory][:steps],),
                         scene_indices=(self.scene_indices[trajectory][:steps],))
        result.__dict__['token_indices'] = self.token_indices
        result.__dict__['_summary_rows'] = self._summary_rows
        return result


@dataclass(frozen=True)
class _Query:
    batch: int
    position: int
    scene: int
    options: tuple[str, ...]
    choice: tuple[int, int, int]
    prefix: tuple[str, ...] = ()


def _materialize_score_rows(rows: Sequence[Tensor], anchor: Tensor) -> Tensor:
    if not rows:
        return anchor.new_empty((0, 0))
    dtype = rows[0].dtype
    for row in rows[1:]:
        dtype = torch.promote_types(dtype, row.dtype)
    return _pad_rows([row.to(dtype) for row in rows], padding_value=-float('inf'))


@dataclass(frozen=True)
class TraceSupervision:
    score_rows: Sequence[ScoreRow]
    score_tokens: tuple[tuple[str, ...], ...]
    targets: Tensor
    # Each scored choice is identified without exposing internal sequence positions.
    choices: tuple[tuple[int, int, int], ...]  # trajectory, scene, action sub-selection
    loss_sum: Tensor
    action_count: int
    unweighted_loss_sum: Tensor
    action_weight_sum: Tensor
    choice_log_probs: Tensor
    choice_correct: Tensor
    branching: tuple[bool, ...]
    value_loss_sum: Tensor | None = None
    value_count: int = 0
    value_position_count: int = 0
    value_predictions: tuple[Tensor, ...] = ()
    return_targets: tuple[Tensor, ...] = ()
    choice_roles: tuple[ActionRole, ...] = ()

    @cached_property
    def action_head_collapse_counts(self) -> Tensor:
        """Detached source/target sums from this result's existing score rows."""
        return action_head_collapse_counts(self.score_rows, self.choice_roles, self.targets,
                                           correctness=self.choice_correct)

    @cached_property
    def scores(self) -> ActionScores:
        """Materialize the public dense table only when explicitly requested."""
        rows = [row if isinstance(row, Tensor) else row() for row in self.score_rows]
        logits = _materialize_score_rows(rows, self.loss_sum)
        return ActionScores(logits, self.score_tokens)

    @property
    def value_loss(self) -> Tensor:
        return self.loss_sum * 0 if self.value_loss_sum is None else (
            self.value_loss_sum / max(1, self.value_count))

    @property
    def loss(self) -> Tensor:
        return self.loss_sum / self.action_weight_sum.clamp_min(1e-12)

    @cached_property
    def teacher_forced_accuracy_counts(self) -> Tensor:
        """Return detached device counts for teacher-forced batch accuracy.

        Entries are correct choices, choices, correct complete actions, and
        complete actions. Only non-forced choices and actions containing them
        count; an action is correct when all its non-forced choices are correct
        under demonstrated prefixes. This does not measure free decoding.
        """
        rows = []
        groups = []
        actions: dict[tuple[int, int], int] = {}
        for row, ((batch, scene, _), branching) in enumerate(
            zip(self.choices, self.branching, strict=True)
        ):
            if branching:
                rows.append(row)
                groups.append(actions.setdefault((batch, scene), len(actions)))
        counts = torch.zeros(4, dtype=torch.long, device=self.choice_correct.device)
        if not rows:
            return counts
        indices = torch.tensor(rows, dtype=torch.long, device=counts.device)
        correct = self.choice_correct.detach().index_select(0, indices).to(torch.long)
        action_indices = torch.tensor(groups, dtype=torch.long, device=counts.device)
        errors = counts.new_zeros(len(actions))
        errors.index_add_(0, action_indices, 1 - correct)
        counts[0] = correct.sum()
        counts[1] = len(rows)
        counts[2] = (errors == 0).sum()
        counts[3] = len(actions)
        return counts


class SceneTracePolicy(nn.Module):
    """Public encode/score/loss/act boundary with explicit completed history."""

    def __init__(self, config: SceneTraceConfig) -> None:
        super().__init__()
        self.policy_config = config
        self.vocabulary = config.vocabulary
        d = config.dimension
        trace_d = config.trace_dimension
        self.scene = SceneInputEncoder(self.vocabulary, dimension=d, heads=config.heads,
                                       layers=config.scene_layers, max_entities=config.max_entities,
                                       loops=config.scene_loops, summary_tokens=config.summary_tokens,
                                       ffn_dimension=config.scene_ffn_dimension,
                                       field_dimension=config.field_dimension,
                                       identity_embedding_dim=config.identity_embedding_dim,
                                       category_embedding_dim=config.category_embedding_dim,
                                       number_embedding_dim=config.number_embedding_dim,
                                       attribute_dimension=config.attribute_dimension)
        summary_dimension = d * config.summary_tokens
        self.scene_to_trace = (nn.Identity() if summary_dimension == trace_d else
                               nn.Linear(summary_dimension, trace_d, bias=False))
        self.trace: TraceBackbone | GDN2TraceBackbone
        if config.trace_backend == 'gdn2':
            self.trace = GDN2TraceBackbone(
                dimension=trace_d, heads=config.gdn2_heads, layers=config.trace_layers,
                loops=config.trace_loops, max_tokens=config.max_trace_tokens,
                key_dimension=config.gdn2_key_dimension, value_dimension=config.gdn2_value_dimension,
                ffn_dimension=config.trace_ffn_dimension, chunk_size=config.gdn2_chunk_size)
        else:
            self.trace = TraceBackbone(dimension=trace_d, heads=config.effective_trace_heads,
                                       layers=config.trace_layers, loops=config.trace_loops,
                                       max_tokens=config.max_trace_tokens,
                                       ffn_dimension=config.trace_ffn_dimension)
        action_d = config.effective_action_head_dimension
        self.action_head = ConditionalActionHead(action_d, d, config.effective_action_heads,
                                                context_dimension=trace_d)
        self.action_encoder = CompleteActionEncoder(trace_d, input_dimension=action_d)
        self.start_action = nn.Parameter(torch.empty(trace_d))
        nn.init.normal_(self.start_action, std=trace_d ** -0.5)
        self.decision_fusion = nn.Linear(2 * trace_d, trace_d, bias=False)
        self.crystal_encoder = CrystalEncoder(
            config.field_dimension or d, d, config.crystal_channels,
            attribute_dimension=config.attribute_dimension)
        self.crystal_head = CrystalHead(action_d)
        self.value_head = ValueHead(config.effective_value_head_dimension, input_dimension=trace_d)
        self.flow_head = (FlowActionHead(action_d, d, trace_d, config.effective_action_heads,
                                         config.flow_layers) if config.action_mode == 'flow' else None)
        self.q_action_encoder = (CurrentActionEncoder(trace_d, d)
                                 if config.action_mode == 'flow' else None)
        self.activation_checkpointing = False
        self._compiled_query_logits: _QueryLogits | None = None
        self.inference_precision = 'fp32'
        self.compilation_targets: tuple[str, ...] = ()
        self.scene_batch_size = _SCENE_BATCH_SIZE
        self.scene_entity_slots = _SCENE_BATCH_ENTITY_SLOTS
        self.scene_attention_cells = _SCENE_BATCH_ATTENTION_CELLS

    def set_scene_attention_backend(self, backend: str) -> None:
        """Select an execution backend without changing saved model weights."""
        self.scene.set_attention_backend(backend)

    def set_scene_batching(self, max_scenes: int, entity_slots: int,
                           attention_cells: int) -> None:
        """Set runtime-only Scene grouping budgets without changing model state."""
        if any(type(value) is not int or value < 1
               for value in (max_scenes, entity_slots, attention_cells)):
            raise ValueError('Scene batching budgets must be positive integers')
        self.scene_batch_size = max_scenes
        self.scene_entity_slots = entity_slots
        self.scene_attention_cells = attention_cells

    def set_activation_checkpointing(self, enabled: bool) -> None:
        """Trade recomputation for training activations without changing semantics."""
        self.activation_checkpointing = enabled
        self.scene.activation_checkpointing = enabled
        self.trace.activation_checkpointing = enabled

    def set_query_compilation(self, enabled: bool) -> None:
        """Compile shared scoring tensors for training and online inference.

        Keep the compiled bound function outside the module tree so saved keys
        remain those of the original weights. Full-graph mode surfaces compiler
        failures and recompile limits.
        """
        targets = set(self.compilation_targets)
        if enabled:
            targets.add('query_head')
        else:
            targets.discard('query_head')
        self.compilation_targets = tuple(sorted(targets))
        if self.flow_head is not None:
            self.flow_head.set_compilation(enabled)
            self._compiled_query_logits = None
            return
        self.action_head.set_inference_compilation(enabled)
        self.crystal_head.set_inference_compilation(enabled)
        if not enabled:
            self._compiled_query_logits = None
            return
        ordinary = compile_training_function(self.action_head.fixed_stage_logits, device=self.device)
        objectless = compile_training_function(self.action_head.objectless_stage_logits,
                                              device=self.device)

        def score(context: Tensor, raw_objects: Tensor, valid: Tensor,
                  paths: Tensor, stages: Tensor, active: Tensor,
                  candidates: Tensor, source_tokens: Tensor, source_slots: Tensor,
                  enabled: tuple[bool, bool]) -> Tensor:
            function = ordinary if raw_objects.shape[1] else objectless
            return function(context, raw_objects, valid, paths, stages, active,
                            candidates, source_tokens, source_slots, enabled)

        self._compiled_query_logits = score

    def set_compilation_targets(self, targets: Sequence[str]) -> None:
        """Replace runtime targets for separate training and inference graphs."""
        selected = set(targets)
        unknown = selected - {'scene', 'action_encoder', 'query_head'}
        if unknown:
            raise ValueError(f'unknown compilation targets: {", ".join(sorted(unknown))}')
        self.scene.set_compilation('scene' in selected)
        self.action_encoder.set_compilation('action_encoder' in selected)
        if self.q_action_encoder is not None:
            self.q_action_encoder.encoder.set_compilation('action_encoder' in selected)
        self.set_query_compilation('query_head' in selected)
        self.compilation_targets = tuple(sorted(selected))

    @property
    def device(self) -> torch.device:
        return self.action_head.operations.weight.device

    def encode(self, trajectories: Sequence[Sequence[PolicyStep]], *,
               map_versions: Sequence[MapVersion | None] | None = None) -> TraceMemory:
        if not trajectories or any(not steps for steps in trajectories):
            raise ProtocolError('empty trajectory batch')
        if map_versions is not None and len(map_versions) != len(trajectories):
            raise ProtocolError('map version batch size mismatch')
        indices: list[tuple[int, ...]] = []
        prepared: list[tuple[PolicyStep, ...]] = []
        arrays: list[ArraySceneInput] = []
        crystals: list[CrystalLayout | None] = []
        legal_refs: list[tuple[str, ...]] = []
        final_versions: list[MapVersion | None] = []
        for b, steps in enumerate(trajectories):
            if any(step.space.terminal for step in steps[:-1]):
                raise ProtocolError('terminal observation must end a trajectory')
            if any(step.action is None for step in steps[:-1]):
                raise ProtocolError('history requires completed actions')
            version = None if map_versions is None else map_versions[b]
            row: list[int] = []
            bound: list[PolicyStep] = []
            for step in steps:
                if step.space.terminal:
                    if step.action not in (None, ()):
                        raise ProtocolError('terminal state has no action')
                    evidence = terminal_result(step.array_scene if isinstance(
                        step, ArrayTraceStep) else step.observation, self.vocabulary)
                    if (step.terminal_outcome is not None and
                            step.terminal_outcome != evidence):
                        raise ProtocolError('terminal outcome contradicts retained evidence')
                    bound.append(replace(step, terminal_outcome=evidence))
                    row.append(-1)
                    continue
                if step.terminal_outcome is not None:
                    raise ProtocolError('nonterminal record contains terminal outcome')
                current: PolicyStep
                if isinstance(step, ArrayTraceStep):
                    item = step.array_scene
                    current = step
                else:
                    if step.prepared is not None and step.scene is None:
                        raise ProtocolError('prepared model input requires its scene')
                    current = _prepare_trace_step(step, step.scene if step.scene is not None else
                                                  SceneInputAdapter().encode(step.observation))
                    assert current.scene is not None
                    if (current.prepared is not None and current.prepared.vocabulary_fingerprint
                            == self.vocabulary.fingerprint()):
                        current.prepared.validate_scene(current.scene)
                        item = ArraySceneInput.from_prepared(current.scene, current.prepared)
                    else:
                        item = ArraySceneInput.from_scene(
                            current.scene, self.vocabulary,
                            max_entities=max(self.policy_config.max_entities, len(current.scene.all_entities)))
                required_refs = tuple(current.space.structure.references)
                prepared_map = current.prepared_map if isinstance(current, ArrayTraceStep) else None
                cached_map = current.cached_map if isinstance(current, ArrayTraceStep) else None
                if (cached_map is not None and cached_map.source is item
                        and cached_map.required_refs == required_refs):
                    prepared_map = prepare_cached_map_input(cached_map, version)
                    item, version = prepared_map.scene, prepared_map.version
                elif (prepared_map is not None and prepared_map.source is item
                        and prepared_map.previous == version
                        and prepared_map.required_refs == required_refs):
                    item, version = prepared_map.scene, prepared_map.version
                else:
                    item, version = scene_map_input(item, self.vocabulary, version,
                                                   required_refs=required_refs)
                row.append(len(arrays))
                arrays.append(item)
                legal_refs.append(required_refs)
                crystals.append(prepare_crystal(item, self.vocabulary, current.space))
                bound.append(current)
            indices.append(tuple(row))
            prepared.append(tuple(bound))
            final_versions.append(version)
        encoded: dict[int, _EncodedScene] = {}
        ordinary = [i for i, crystal in enumerate(crystals) if crystal is None]
        layouts = {i: prepare_owner_layout(arrays[i], self.vocabulary,
                                          referenced_refs=legal_refs[i])
                   for i in ordinary}
        for local_batch in _scene_batches([arrays[i] for i in ordinary], summary_tokens=self.policy_config.summary_tokens,
                                    heads=self.policy_config.heads,
                                    max_scenes=self.scene_batch_size,
                                    entity_slots=self.scene_entity_slots,
                                    attention_cells=self.scene_attention_cells,
                                    counts=[layouts[i].interaction_count for i in ordinary]):
            batch = tuple(ordinary[i] for i in local_batch)
            inputs = [arrays[i] for i in batch]
            width = _scene_batch_width(
                max(layouts[i].interaction_count for i in batch), len(inputs),
                summary_tokens=self.policy_config.summary_tokens, heads=self.policy_config.heads,
                entity_slots=self.scene_entity_slots, attention_cells=self.scene_attention_cells)
            values = self._encoded_scenes(self.scene.forward_arrays(inputs, padded_entities=width,
                                                                         layouts=[layouts[i] for i in batch]))
            encoded.update(zip(batch, values, strict=True))
        crystal_indices = [index for index, layout in enumerate(crystals) if layout is not None]
        for start in range(0, len(crystal_indices), self.scene_batch_size):
            crystal_batch = crystal_indices[start:start + self.scene_batch_size]
            crystal_layouts = [crystals[index] for index in crystal_batch]
            present = [layout for layout in crystal_layouts if layout is not None]
            summaries, object_rows = self.crystal_encoder.forward_batch(present, self.scene)
            summaries = self.scene_to_trace(summaries)
            bank = SceneObjectBank.from_rows(object_rows, self.action_head.objects.weight)
            for object_index, (index, layout, summary) in enumerate(zip(
                crystal_batch, present, summaries.unbind(0), strict=True,
            )):
                encoded[index] = _EncodedScene(
                    summary[None], summary.new_empty((0, summary.shape[-1])),
                    bank, object_index, layout.references)
        ordered = [encoded[i] for i in range(len(arrays))]
        summaries = torch.stack([item.summary for item in ordered]) if ordered else (
            self.action_head.operations.weight.new_empty((0, 1, self.policy_config.trace_dimension)))
        object_bank = SceneObjectBank.combine(
            [(item.object_bank, item.object_index) for item in ordered],
            self.action_head.objects.weight)
        return TraceMemory(tuple(prepared), tuple(item.maps for item in ordered), summaries,
                           tuple(indices), object_bank,
                           tuple(item.references for item in ordered),
                           tuple(item.scene_type for item in arrays), tuple(final_versions), tuple(crystals))

    def _encode_scene_batch(self, inputs: Sequence[SceneInput],
                            prepared: Sequence[PreparedSceneInput | None] | None = None,
                            ) -> tuple[_EncodedScene, ...]:
        # Mixed batches prepare only the raw members; existing prepared members
        # never pass through collate. The all-raw path retains ordinary batching.
        scenes = self.scene(inputs) if prepared is None else self.scene.forward_prepared(inputs, [
            item if item is not None else PreparedSceneInput.from_scene(
                scene, self.vocabulary, max_entities=self.policy_config.max_entities)
            for scene, item in zip(inputs, prepared, strict=True)
        ])
        return self._encoded_scenes(scenes)

    def _encoded_scenes(self, scenes: SceneVectors) -> tuple[_EncodedScene, ...]:
        result = []
        bank = SceneObjectBank.from_groups(
            (scenes.records, scenes.maps, scenes.attachments),
            tuple(tuple(len(refs) for refs in references) for references in (
                scenes.references, scenes.map_references, scenes.attachment_references)))
        # Scene object buckets stay intact; only explicit legacy consumers
        # materialize ragged row views, outside the training gather paths.
        summaries = self.scene_to_trace(scenes.summaries.flatten(1))
        for i, summary in enumerate(summaries.unbind(0)):
            refs = scenes.references[i]
            map_refs = scenes.map_references[i]
            attached_refs = scenes.attachment_references[i]
            result.append(_EncodedScene(summary.reshape(1, -1),
                                        summary.new_empty((0, self.policy_config.trace_dimension)),
                                        bank, i, refs + map_refs + attached_refs))
        return tuple(result)

    def _action_input(self, memory: TraceMemory, scene: int, token: str, role: int) -> Tensor:
        index = memory.token_indices[scene].get(token)
        if index is None:
            raise ProtocolError('unknown action reference')
        return self.action_head.operations.weight[index] if index < len(SYMBOLS) else (
            self.action_head.objects(memory.objects[scene][index - len(SYMBOLS)]))

    def _scene_inputs(self, memory: TraceMemory, scene: int, step: PolicyStep,
                      map_version: str | None) -> tuple[Tensor, str | None]:
        version = step.map_version if isinstance(step, ArrayTraceStep) else _map_version(step.observation)
        return memory._summary_rows[scene], version if version is not None else map_version

    def _action_components(self, memory: TraceMemory, scene: int, step: PolicyStep,
                           action: tuple[str, ...]) -> tuple[Tensor, tuple[ActionRole, ...]]:
        components, roles = self._action_components_many(
            memory, ((scene, step, action),))
        return components[0], roles[0]

    def _action_components_many(
        self, memory: TraceMemory,
        actions: Sequence[tuple[int, PolicyStep, tuple[str, ...]]],
    ) -> tuple[list[Tensor], list[tuple[ActionRole, ...]]]:
        """Resolve action tokens together and project all referenced objects once."""
        roles_by_action: list[tuple[ActionRole, ...]] = []
        resolved: list[list[Tensor | None]] = []
        operation_ids: list[int] = []
        operation_slots: list[tuple[int, int]] = []
        object_rows: list[tuple[int, int]] = []
        object_slots: list[tuple[int, int]] = []
        crystal_actions: list[tuple[int, CrystalLayout, str]] = []
        for action_index, (scene, step, action) in enumerate(actions):
            structure = step.structure or step.space.structure
            complete = CompleteAction.from_tokens(action, structure)
            crystal = memory.crystals[scene] if memory.crystals else None
            if crystal is not None and complete.operation == 'choose_option':
                operation = self.action_head.operations.weight[SYMBOLS.index('choose_option')]
                crystal_actions.append((action_index, crystal, action[1]))
                resolved.append([operation, None, None, None])
                roles_by_action.append(('operation', 'tool', 'x', 'y'))
                continue
            tokens = (complete.operation, *(item.reference for item in complete.references))
            roles_list: list[ActionRole] = ['operation']
            roles_list.extend(item.role for item in complete.references)
            roles = tuple(roles_list)
            roles_by_action.append(roles)
            values: list[Tensor | None] = []
            indices = memory.token_indices[scene]
            for token_index, token in enumerate(tokens):
                index = indices.get(token)
                if index is None:
                    raise ProtocolError('unknown action reference')
                if index < len(SYMBOLS):
                    values.append(None)
                    operation_ids.append(index)
                    operation_slots.append((action_index, token_index))
                else:
                    values.append(None)
                    object_rows.append((scene, index - len(SYMBOLS)))
                    object_slots.append((action_index, token_index))
            resolved.append(values)
        if crystal_actions:
            coordinates = self.crystal_head.action_components_batch(
                [layout for _, layout, _ in crystal_actions],
                [reference for _, _, reference in crystal_actions],
                self.action_head.operations.weight[SYMBOLS.index('choose_option')])
            for (action_index, _, _), coordinate_values in zip(crystal_actions, coordinates.unbind(0), strict=True):
                resolved[action_index][1:] = list(coordinate_values.unbind(0))
        if operation_ids:
            operations = self.action_head.operations(torch.tensor(operation_ids, device=self.device))
            for (action_index, token_index), value in zip(
                operation_slots, operations.unbind(0), strict=True,
            ):
                resolved[action_index][token_index] = value
        for start in range(0, len(object_rows), _SCENE_BATCH_ENTITY_SLOTS):
            projected = self.action_head.objects(
                memory.object_bank.gather_objects(
                    object_rows[start:start + _SCENE_BATCH_ENTITY_SLOTS]))
            slots = object_slots[start:start + _SCENE_BATCH_ENTITY_SLOTS]
            for (action_index, token_index), value in zip(
                slots, projected.unbind(0), strict=True,
            ):
                resolved[action_index][token_index] = value
        components = [torch.stack([value for value in row if value is not None])
                      for row in resolved]
        return components, roles_by_action

    def _check_trace_length(self, length: int) -> None:
        if length > self.policy_config.max_trace_tokens:
            raise ProtocolError('trace resource limit exceeded; history was not truncated')

    def _sequence_row(self, memory: TraceMemory, batch: int, prefix: tuple[str, ...] | None,
                      completed_actions: dict[int, Tensor] | None = None,
                      ) -> tuple[Tensor, list[_Query]]:
        pieces: list[Tensor] = []
        queries: list[_Query] = []
        steps = memory.trajectories[batch]
        # Teacher actions are encoded before Trace; neither the current label nor
        # a future Scene can feed the Scene position that predicts this action.
        completed = {} if completed_actions is None else completed_actions
        if completed_actions is None:
            components = []
            component_roles = []
            action_steps = []
            for t, step in enumerate(steps):
                if step.space.terminal or t == len(steps) - 1 or steps[t + 1].space.terminal:
                    continue
                if step.action is None:
                    raise ProtocolError('supervision requires an action')
                values, roles = self._action_components(memory, memory.scene_indices[batch][t],
                                                        step, step.action)
                components.append(values)
                component_roles.append(roles)
                action_steps.append(t)
            if components:
                encoded = self.action_encoder(components, component_roles)
                completed = dict(zip(action_steps, encoded.unbind(0), strict=True))
        length = 0
        for t, step in enumerate(steps):
            if step.space.terminal:
                if step.action not in (None, ()):
                    raise ProtocolError('terminal state has no action')
                if prefix is not None and t == len(steps) - 1:
                    raise ProtocolError('cannot score a completed action')
                continue
            scene = memory.scene_indices[batch][t]
            vectors = memory._summary_rows[scene]
            previous = self.start_action if t == 0 else completed[t - 1]
            pieces.append(torch.cat((vectors, previous[None].to(vectors.dtype)), dim=-1))
            length += 1
            last = t == len(steps) - 1
            action = prefix if prefix is not None and last else step.action
            if action is None:
                raise ProtocolError('supervision requires an action')
            if prefix is None:
                structure = step.structure or step.space.structure
                cursor = structure.start()
                for j, token in enumerate(action):
                    queries.append(_Query(batch, length - 1, scene, structure.choices(cursor),
                                          (batch, t, j), action[:j]))
                    cursor = structure.advance(cursor, token)
            if prefix is not None and last:
                options = step.space.options(action)
                if not options:
                    raise ProtocolError('cannot score a completed action')
                queries.append(_Query(batch, length - 1, scene, options,
                                      (batch, t, len(action)), action))
        self._check_trace_length(length)
        return (self.decision_fusion(torch.cat(pieces)) if pieces else memory.summaries.new_empty(
            (0, self.policy_config.trace_dimension))), queries

    def _sequence(self, memory: TraceMemory, prefixes: Sequence[tuple[str, ...] | None] | None
                  ) -> tuple[Tensor, list[_Query]]:
        action_locations: list[tuple[int, int]] = []
        action_requests: list[tuple[int, PolicyStep, tuple[str, ...]]] = []
        for batch, steps in enumerate(memory.trajectories):
            for t, step in enumerate(steps):
                if step.space.terminal or t == len(steps) - 1 or steps[t + 1].space.terminal:
                    continue
                if step.action is None:
                    raise ProtocolError('supervision requires an action')
                scene = memory.scene_indices[batch][t]
                action_locations.append((batch, t))
                action_requests.append((scene, step, step.action))
        completed_by_row: list[dict[int, Tensor]] = [dict() for _ in memory.trajectories]
        if action_requests:
            components, roles = self._action_components_many(memory, action_requests)
            encoded = self.action_encoder(components, roles)
            for (batch_index, timestep), value in zip(
                action_locations, encoded.unbind(0), strict=True,
            ):
                completed_by_row[batch_index][timestep] = value
        rows = []
        queries = []
        for b in range(len(memory.trajectories)):
            row, requests = self._sequence_row(
                memory, b, None if prefixes is None else prefixes[b], completed_by_row[b])
            rows.append(row)
            queries.extend(requests)
        if isinstance(self.trace, GDN2TraceBackbone) and any(len(row) for row in rows):
            packed, layout = pack_trace_rows(rows, chunk_size=self.trace.config.chunk_size)
            # This is the explicit packed-Trace -> query layout boundary.
            return layout.restore(self.trace.forward_packed(packed, layout)), queries
        inputs = _pad_rows(rows)
        length = inputs.shape[1]
        padding = torch.arange(length, device=self.device)[None] >= torch.tensor(
            [len(row) for row in rows], device=self.device)[:, None]
        if length == 0:
            return inputs, queries
        return self.trace(inputs, padding), queries

    def _conditioned_query(self, memory: TraceMemory, scene: int, context: Tensor,
                           prefix: tuple[str, ...]) -> Tensor:
        objects = self.action_head.objects(memory.objects[scene])
        query = self.action_head.context(context)
        for i, token in enumerate(prefix):
            query = self.action_head.read_query(query, objects, action_role(prefix[:i]))
            selected = self._action_input(memory, scene, token, i)
            query = self.action_head.advance(query, selected)
        return self.action_head.read_query(query, objects, action_role(prefix))

    def _candidate_logits(self, memory: TraceMemory, scene: int, context: Tensor,
                          prefix: tuple[str, ...], options: tuple[str, ...]) -> Tensor:
        query = self._conditioned_query(memory, scene, context, prefix)
        candidates = torch.stack([self._action_input(memory, scene, token, 0)
                                  for token in options])
        return self.action_head.scores(query, candidates)

    def _selection_scores(self, memory: TraceMemory, scene: int,
                          context: Tensor) -> tuple[tuple[str, ...], Tensor]:
        structure = next(step.structure or step.space.structure
                         for row, indices in zip(memory.trajectories, memory.scene_indices, strict=True)
                         for step, index in zip(row, indices, strict=True) if index == scene)
        options = ('finish', *(ref for ref, _ in structure.candidates or ()))
        return options, self._candidate_logits(memory, scene, context,
                                               ('select_cards',), options)

    def _batch_candidate_logits(self, memory: TraceMemory, hidden: Tensor,
                                queries: list[_Query]) -> QueryScores:
        score_queries: _QueryLogits = self.action_head.fixed_stage_logits
        if self.training and torch.is_grad_enabled() and self._compiled_query_logits is not None:
            score_queries = self._compiled_query_logits
        contexts: dict[tuple[int, int, int], list[int]] = {}
        outputs: dict[int, Tensor] = {}
        buckets: list[QueryBucket] = []
        for i, query in enumerate(queries):
            if len(query.prefix) > 2:
                # ActionStructure is generic: deeper public prefixes retain
                # independent conditioning, outside the compiled ordinary path.
                outputs[i] = self._candidate_logits(
                    memory, query.scene, hidden[query.batch, query.position],
                    query.prefix, query.options)
            else:
                contexts.setdefault((query.batch, query.position, query.scene), []).append(i)
        groups: dict[tuple[int, int, int, int], list[list[int]]] = {}
        for indices in contexts.values():
            scene = queries[indices[0]].scene
            object_count = memory.object_bank.lengths[scene]
            objects = (1 << (object_count - 1).bit_length() if object_count else 0)
            candidates = 1 << (max(len(queries[i].options) for i in indices) - 1).bit_length()
            requests = 1 << (len(indices) - 1).bit_length()
            sources = max(1, len({queries[i].prefix[0] for i in indices if queries[i].prefix}))
            sources = 1 << (sources - 1).bit_length()
            if score_queries is self._compiled_query_logits:
                # Dynamo specializes zero/one dimensions even with dynamic=True.
                # Masked padding keeps those cases in the ordinary dynamic graph.
                objects = max(2, objects) if objects else 0
                candidates, requests, sources = (
                    max(2, value) for value in (candidates, requests, sources))
            groups.setdefault((objects, candidates, requests, sources), []).append(indices)
        for (objects, candidates, requests, sources), context_groups in sorted(groups.items()):
            # Capacities bound temporary read/candidate tables, not legal actions.
            # Oversized contexts run alone without truncation.
            budget = max(1, min(128 // requests,
                                _SCENE_BATCH_ENTITY_SLOTS // (max(1, objects) * requests),
                                _SCENE_BATCH_ENTITY_SLOTS // (candidates * requests),
                                _SCENE_BATCH_ATTENTION_CELLS // (
                                    self.policy_config.effective_action_heads * max(1, objects) * requests)))
            size = 1 << (budget.bit_length() - 1)
            for start in range(0, len(context_groups), size):
                batch_groups = context_groups[start:start + size]
                capacity = 1 << (len(batch_groups) - 1).bit_length()
                representatives = [queries[indices[0]] for indices in batch_groups]
                raw, valid = memory.object_bank.gather(
                    [request.scene for request in representatives], objects,
                    batch_capacity=capacity)
                locations = torch.tensor([[request.batch, request.position]
                                          for request in representatives]
                                         + [[0, 0]] * (capacity - len(representatives)),
                                         dtype=torch.long, device='cpu').to(hidden.device)
                context = self.action_head.context(hidden[locations[:, 0], locations[:, 1]])
                path_rows = []
                stage_rows = []
                active_rows = []
                candidate_rows = []
                source_token_rows = []
                source_slot_rows = []
                try:
                    for indices in batch_groups:
                        operation_prefixes = tuple(dict.fromkeys(
                            queries[i].prefix[0] for i in indices if queries[i].prefix))
                        operation_slots = {token: slot for slot, token in enumerate(operation_prefixes)}
                        paths = []
                        stages = []
                        candidate_ids = []
                        source_slots = []
                        for i in indices:
                            request = queries[i]
                            tokens = memory.token_indices[request.scene]
                            prefix = [tokens[token] for token in request.prefix]
                            paths.append(prefix + [0] * (2 - len(prefix)))
                            stages.append(len(prefix))
                            source_slots.append(operation_slots[request.prefix[0]] if prefix else 0)
                            candidate_ids.append([tokens[token] for token in request.options]
                                                 + [0] * (candidates - len(request.options)))
                        tokens = memory.token_indices[queries[indices[0]].scene]
                        source_token_rows.append([tokens[token] for token in operation_prefixes]
                                                 + [0] * (sources - len(operation_prefixes)))
                        source_slot_rows.append(source_slots + [0] * (requests - len(indices)))
                        path_rows.append(paths + [[0, 0]] * (requests - len(indices)))
                        stage_rows.append(stages + [0] * (requests - len(indices)))
                        active_rows.append([True] * len(indices) + [False] * (requests - len(indices)))
                        candidate_rows.append(candidate_ids + [[0] * candidates]
                                              * (requests - len(indices)))
                except KeyError as error:
                    raise ProtocolError('legal option lacks an encoded entity') from error
                missing = capacity - len(batch_groups)
                source_token_rows.extend([[0] * sources] * missing)
                source_slot_rows.extend([[0] * requests] * missing)
                path_rows.extend([[[0, 0]] * requests] * missing)
                stage_rows.extend([[0] * requests] * missing)
                active_rows.extend([[False] * requests] * missing)
                candidate_rows.extend([[[0] * candidates] * requests] * missing)
                enabled = (any(stage >= 1 for row in stage_rows for stage in row),
                           any(stage == 2 for row in stage_rows for stage in row))
                query_inputs = (
                    context, raw, valid,
                    torch.tensor(path_rows, dtype=torch.long, device='cpu').to(hidden.device),
                    torch.tensor(stage_rows, dtype=torch.long, device='cpu').to(hidden.device),
                    torch.tensor(active_rows, dtype=torch.bool, device='cpu').to(hidden.device),
                    torch.tensor(candidate_rows, dtype=torch.long, device='cpu').to(hidden.device),
                    torch.tensor(source_token_rows, dtype=torch.long, device='cpu').to(hidden.device),
                    torch.tensor(source_slot_rows, dtype=torch.long, device='cpu').to(hidden.device))
                if score_queries is self._compiled_query_logits:
                    # Independent capacities must not acquire equality guards
                    # just because they happened to match on the first call.
                    dimensions = ((0,), (0, 1), (0, 1), (0, 1), (0, 1),
                                  (0, 1), (0, 1, 2), (0, 1), (0, 1))
                    for tensor, axes in zip(query_inputs, dimensions, strict=True):
                        torch._dynamo.mark_dynamic(
                            tensor, [axis for axis in axes if tensor.shape[axis] > 1])
                scores = score_queries(*query_inputs, enabled)
                indices = [index for group in batch_groups
                           for index in (*group, *([-1] * (requests - len(group))))]
                indices.extend([-1] * (missing * requests))
                buckets.append(QueryBucket.create(scores.flatten(0, 1), indices,
                    [len(queries[index].options) if index >= 0 else 0 for index in indices]))
        return QueryScores(len(queries), buckets, overrides=outputs)

    def _score_rows(self, memory: TraceMemory, hidden: Tensor,
                queries: list[_Query]) -> Sequence[ScoreRow]:
        rows: dict[int, Tensor] = {}
        requests: list[_Query] = []
        bindings: list[tuple[int, int, tuple[int, ...] | None]] = []
        selections: dict[tuple[int, int, int], int] = {}
        structures = {scene: step.structure or step.space.structure
                      for row, indices in zip(memory.trajectories, memory.scene_indices, strict=True)
                      for step, scene in zip(row, indices, strict=True) if scene >= 0}
        for i, request in enumerate(queries):
            crystal = memory.crystals[request.scene] if memory.crystals else None
            if crystal is not None and request.prefix == ('choose_option',):
                query = self._conditioned_query(memory, request.scene,
                                                hidden[request.batch, request.position], request.prefix)
                rows[i] = self.crystal_head.scores(query, crystal, request.options)
                continue
            if len(request.options) == 1:
                rows[i] = hidden.new_zeros(1)
                continue
            if request.prefix and request.prefix[0] == 'select_cards':
                key = request.batch, request.position, request.scene
                job = selections.get(key)
                if job is None:
                    options = ('finish', *(ref for ref, _ in structures[request.scene].candidates or ()))
                    job = len(requests)
                    requests.append(replace(request, prefix=('select_cards',), options=options))
                    selections[key] = job
                options = requests[job].options
                bindings.append((i, job, tuple(options.index(token) for token in request.options)))
            else:
                bindings.append((i, len(requests), None))
                requests.append(request)
        scores = self._batch_candidate_logits(memory, hidden, requests)
        return scores.remap(len(queries), bindings, overrides=rows)

    def _scores(self, memory: TraceMemory, hidden: Tensor,
                queries: list[_Query]) -> ActionScores:
        rows = self._score_rows(memory, hidden, queries)
        logits = _materialize_score_rows(
            [row if isinstance(row, Tensor) else row() for row in rows], hidden)
        return ActionScores(logits, tuple(request.options for request in queries))

    def _selected_statistics(
        self, memory: TraceMemory, hidden: Tensor, queries: list[_Query],
        targets: list[int], *, accuracy: bool = True,
    ) -> tuple[Sequence[ScoreRow], Tensor, Tensor]:
        """Reduce legal rows in bounded candidate buckets without a global table."""
        ordinary = []
        ordinary_indices = []
        score_rows: dict[int, Tensor | Callable[[], Tensor]] = {}
        probabilities: dict[int, Tensor] = {}
        correct: dict[int, Tensor] = {}
        ranks = []
        for i, request in enumerate(queries):
            step = memory.trajectories[request.batch][request.choice[1]]
            structure = step.structure or step.space.structure
            ranks.append(structure.greedy_ranks(structure.cursor(request.prefix)))
            crystal = memory.crystals[request.scene] if memory.crystals else None
            if len(request.options) == 1:
                score_rows[i] = hidden.new_zeros(1)
                probabilities[i] = hidden.new_zeros((), dtype=torch.float32)
                correct[i] = torch.ones((), dtype=torch.bool, device=hidden.device)
            elif crystal is not None and request.prefix == ('choose_option',):
                query = self._conditioned_query(memory, request.scene,
                                                hidden[request.batch, request.position], request.prefix)
                reference = request.options[targets[i]]
                if accuracy:
                    probabilities[i], correct[i] = self.crystal_head.selected_statistics(
                        query, crystal, reference)
                else:
                    probabilities[i] = self.crystal_head.log_prob(query, crystal, reference)
                    correct[i] = torch.zeros((), dtype=torch.bool, device=hidden.device)
                score_rows[i] = partial(
                    self.crystal_head.materialize_scores, query, crystal, request.options,
                    autocast_enabled=torch.is_autocast_enabled(query.device.type),
                    autocast_dtype=torch.get_autocast_dtype(query.device.type))
            else:
                ordinary.append(request)
                ordinary_indices.append(i)
        ordinary_rows = self._score_rows(memory, hidden, ordinary)
        if isinstance(ordinary_rows, QueryScores):
            scores = ordinary_rows.remap(len(queries), [
                (index, local, None) for local, index in enumerate(ordinary_indices)
            ], overrides=score_rows)
            for bucket in scores.buckets:
                values, matches = bucket.selected_statistics(targets, ranks=ranks)
                for index, value, match in zip(bucket.indices, values.unbind(), matches.unbind(),
                                                strict=True):
                    if index >= 0:
                        probabilities[index] = value
                        correct[index] = match
            for index, row in scores.overrides.items():
                if index in probabilities:
                    continue
                value = row if isinstance(row, Tensor) else row()
                probabilities[index] = action_log_softmax(value.float())[targets[index]]
                correct[index] = greedy_argmax(value[None], [ranks[index]])[0].eq(targets[index])
            log_probs = torch.stack([probabilities[i] for i in range(len(queries))]) if queries else (
                hidden.new_empty((0,), dtype=torch.float32))
            correctness = torch.stack([correct[i] for i in range(len(queries))]) if queries else (
                torch.empty(0, dtype=torch.bool, device=hidden.device))
            return scores, log_probs, correctness
        # Preserve custom policy scorers that return public ragged rows.
        materialized_rows = [row if isinstance(row, Tensor) else row() for row in ordinary_rows]
        ordinary_by_index = dict(zip(ordinary_indices, materialized_rows, strict=True))
        groups: dict[int, list[int]] = {}
        for i, row in zip(ordinary_indices, materialized_rows, strict=True):
            score_rows[i] = row
            capacity = 1 << (len(queries[i].options) - 1).bit_length()
            groups.setdefault(capacity, []).append(i)
        for capacity, indices in sorted(groups.items()):
            budget = max(1, min(128, _SCENE_BATCH_ENTITY_SLOTS // capacity))
            size = 1 << (budget.bit_length() - 1)
            for start in range(0, len(indices), size):
                group = indices[start:start + size]
                rows = [ordinary_by_index[i] for i in group]
                logits = _pad_rows(rows, length=capacity, padding_value=-float('inf')).float()
                row_capacity = 1 << (len(group) - 1).bit_length()
                logits = _pad_batch_rows(logits, row_capacity)
                labels = torch.tensor([targets[i] for i in group] + [0] * (row_capacity - len(group)),
                                      dtype=torch.long, device=hidden.device)
                lengths = [len(queries[i].options) for i in group] + [1] * (
                    row_capacity - len(group))
                legal = torch.tensor([[slot < length for slot in range(capacity)]
                                      for length in lengths], dtype=torch.bool,
                                     device='cpu').to(hidden.device)
                losses = action_cross_entropy(logits, labels, legal)[:len(group)]
                matches = greedy_argmax(logits, [ranks[i] for i in group] +
                                        [(0,)] * (row_capacity - len(group))).eq(labels)[:len(group)]
                for i, loss, match in zip(group, losses.unbind(), matches.unbind(), strict=True):
                    probabilities[i] = -loss
                    correct[i] = match
        log_probs = torch.stack([probabilities[i] for i in range(len(queries))]) if queries else (
            hidden.new_empty((0,), dtype=torch.float32))
        correctness = torch.stack([correct[i] for i in range(len(queries))]) if queries else (
            torch.empty(0, dtype=torch.bool, device=hidden.device))
        return tuple(score_rows[i] for i in range(len(queries))), log_probs, correctness

    def score(self, memory: TraceMemory, prefixes: Sequence[tuple[str, ...]],
              spaces: Sequence[ActionSpace]) -> ActionScores:
        if self.flow_head is not None:
            raise ProtocolError('Flow uses joint endpoint scores; use flow_endpoint_logits')
        if len(prefixes) != len(memory.trajectories) or len(spaces) != len(prefixes):
            raise ProtocolError('action batch size mismatch')
        if any(s != t[-1].space for s, t in zip(spaces, memory.trajectories, strict=True)):
            raise ProtocolError('action space does not match current observation')
        hidden, queries = self._sequence(memory, prefixes)
        return self._scores(memory, hidden, queries)

    def supervise(self, memory: TraceMemory, *, value_loss_kind: str = 'huber',
                  advantage_strength: float = 0.0,
                  advantage_temperature: float = 1.0, advantage_min_weight: float = 0.2,
                  advantage_max_weight: float = 5.0) -> TraceSupervision:
        """Supervise returns and complete actions, with optional detached AWR weights."""
        if self.flow_head is not None:
            raise ProtocolError('Flow uses flow_supervision(decision_features(memory))')
        if value_loss_kind not in ('huber', 'mse'):
            raise ValueError('value loss kind must be huber or mse')
        if not math.isfinite(advantage_strength) or not 0 <= advantage_strength <= 1:
            raise ValueError('advantage strength must be finite and in [0, 1]')
        if not math.isfinite(advantage_temperature) or advantage_temperature <= 0:
            raise ValueError('advantage temperature must be finite and positive')
        if (not math.isfinite(advantage_min_weight) or not math.isfinite(advantage_max_weight)
                or not 0 < advantage_min_weight <= 1 <= advantage_max_weight):
            raise ValueError('advantage weights must be finite with 0 < minimum <= 1 <= maximum')
        hidden, queries = self._sequence(memory, None)
        targets = []
        active_actions = set()
        for request in queries:
            options = request.options
            b, t, j = request.choice
            action = memory.trajectories[b][t].action
            assert action is not None
            targets.append(options.index(action[j]))
            if len(options) > 1:
                active_actions.add((b, t))
        labels = torch.tensor(targets, dtype=torch.long, device=self.device)
        rows, log_probs, correct = self._selected_statistics(memory, hidden, queries, targets)
        unweighted_total = -log_probs.sum() if active_actions else hidden.sum() * 0
        value_predictions: list[Tensor] = []
        return_targets: list[Tensor] = []
        value_total = unweighted_total * 0
        value_returns: list[tuple[float, ...]] = []
        value_batches = []
        for b, steps in enumerate(memory.trajectories):
            returns = trajectory_returns(steps, self.vocabulary)
            if not returns:
                continue
            value_returns.append(returns)
            value_batches.append(b)
        weights: dict[tuple[int, int], Tensor] = {}
        if value_returns:
            bucket = ValueBucket.evaluate(self.value_head, hidden, value_batches, value_returns)
            value_total = bucket.loss_sum(kind=value_loss_kind)
            predictions, values = bucket.public_rows()
            value_predictions.extend(predictions)
            return_targets.extend(values)
            if advantage_strength:
                # Scene outputs precede the demonstrated action. No policy
                # gradient may change its own weights by manipulating value.
                mixed = bucket.action_weights(
                    strength=advantage_strength, temperature=advantage_temperature,
                    minimum=advantage_min_weight, maximum=advantage_max_weight)
                for index, (b, length) in enumerate(zip(bucket.batches, bucket.lengths, strict=True)):
                    for t, weight in enumerate(mixed[index, :length].unbind()):
                        weights[b, t] = weight
        one = log_probs.new_ones(())
        action_weight_sum = (torch.stack([weights.get(key, one) for key in sorted(active_actions)]).sum()
                             if active_actions else log_probs.new_zeros(()))
        if advantage_strength and weights and queries:
            choice_weights = torch.stack([weights.get((q.batch, q.choice[1]), one) for q in queries])
            total = -(log_probs * choice_weights).sum()
        else:
            total = unweighted_total
        return TraceSupervision(
            score_rows=rows, score_tokens=tuple(q.options for q in queries), targets=labels,
            choices=tuple(q.choice for q in queries), loss_sum=total, action_count=len(active_actions),
            unweighted_loss_sum=unweighted_total, action_weight_sum=action_weight_sum,
            choice_log_probs=log_probs, choice_correct=correct,
            branching=tuple(len(q.options) > 1 for q in queries), value_loss_sum=value_total,
            value_count=len(value_predictions), value_position_count=sum(len(row) for row in value_predictions),
            value_predictions=tuple(value_predictions), return_targets=tuple(return_targets),
            choice_roles=tuple(action_role(q.prefix) for q in queries))

    def loss(self, memory: TraceMemory) -> Tensor:
        if self.flow_head is not None:
            return self.flow_supervision(self.decision_features(memory)).loss
        return self.supervise(memory).loss

    def decision_features(self, memory: TraceMemory) -> DecisionFeatures:
        """Reuse one causal backbone pass across Flow, Q and V losses."""
        prefixes = tuple(() if not steps[-1].space.terminal and steps[-1].action is None
                         else None for steps in memory.trajectories)
        hidden, _ = self._sequence(memory, prefixes)
        locations = tuple((batch, timestep) for batch, steps in enumerate(memory.trajectories)
                          for timestep, step in enumerate(steps) if not step.space.terminal)
        scenes = tuple(memory.scene_indices[batch][timestep] for batch, timestep in locations)
        states = torch.stack([hidden[batch, timestep] for batch, timestep in locations]) if locations else (
            hidden.reshape(-1, self.policy_config.trace_dimension)[:0])
        return DecisionFeatures(memory, hidden, locations, scenes, states)

    def flow_supervision(self, features: DecisionFeatures, *, action_weights: Tensor | None = None,
                         generator: torch.Generator | None = None) -> FlowSupervision:
        return flow_supervision(self, features, action_weights=action_weights, generator=generator)

    def flow_endpoint_logits(self, features: DecisionFeatures,
                             noisy_actions: Sequence[tuple[str, ...]], times: Tensor) -> tuple[Tensor, ...]:
        return flow_endpoint_logits(self, features, noisy_actions, times)

    def encode_current_actions(self, features: DecisionFeatures) -> Tensor:
        """Trainable Q action representations, including labels without a next decision."""
        if self.q_action_encoder is None:
            raise ProtocolError('current-action Q encoding requires a Flow model')
        actions = []
        for batch, timestep in features.locations:
            action = features.memory.trajectories[batch][timestep].action
            if action is None:
                raise ProtocolError('current-action Q encoding requires complete action labels')
            actions.append(action)
        if not actions:
            return features.states.new_empty((0, self.policy_config.trace_dimension))
        encoded: Tensor = self.q_action_encoder(
            flow_layouts(features.memory, features.scenes), actions,
            [features.memory.objects[scene] for scene in features.scenes],
            [features.memory.references[scene] for scene in features.scenes])
        return encoded

    def predict_values(self, memory: TraceMemory) -> tuple[ValuePrediction, ...]:
        """Predict one pre-action V per nonterminal decision, with or without labels."""
        prefixes = tuple(() if not steps[-1].space.terminal and steps[-1].action is None
                         else None for steps in memory.trajectories)
        hidden, _ = self._sequence(memory, prefixes)
        lengths = [sum(not step.space.terminal for step in steps)
                   for steps in memory.trajectories]
        return tuple(ValuePrediction(self.value_head(hidden[b, :length]).float())
                     for b, length in enumerate(lengths))

    def predict_transitions(self, memory: TraceMemory) -> tuple[tuple[ValueTransition, ...], ...]:
        """Expose observed rewards and aligned V without adding a TD training target."""
        predictions = self.predict_values(memory)
        rows = []
        for steps, prediction in zip(memory.trajectories, predictions, strict=True):
            rewards = trajectory_rewards(steps, self.vocabulary)
            transitions = []
            for index, value in enumerate(prediction.values.unbind()):
                following = steps[index + 1] if index + 1 < len(steps) else None
                observation = (following.array_scene if isinstance(following, ArrayTraceStep)
                               else following.observation if following is not None else None)
                terminated = bool(following is not None and following.space.terminal
                                  and observation is not None
                                  and terminal_result(observation, self.vocabulary) is not None)
                next_value = (value.new_zeros(()) if terminated else
                              prediction.values[index + 1] if index + 1 < len(prediction.values)
                              else None)
                transitions.append(ValueTransition(value, rewards[index], next_value,
                                                   terminated, next_value is None))
            rows.append(tuple(transitions))
        return tuple(rows)

    def log_prob(self, memory: TraceMemory, actions: Sequence[tuple[str, ...]]) -> Tensor:
        """Recompute each current complete action with the same legal prefixes."""
        if self.flow_head is not None:
            raise ProtocolError('Flow endpoint scores are not exact complete-action log probabilities')
        if len(actions) != len(memory.trajectories):
            raise ProtocolError('action batch size mismatch')
        rows = []
        for b, action in enumerate(actions):
            view = memory.prefix(b, len(memory.trajectories[b]))
            step = view.trajectories[0][-1]
            structure = step.structure or step.space.structure
            structure.complete_command(structure.cursor(action), revision=step.space.revision)
            hidden, _ = self._sequence(view, [()])
            scene = view.scene_indices[0][-1]
            position = hidden.shape[1] - 1
            queries = [_Query(0, position, scene, structure.choices(structure.cursor(action[:j])),
                              (0, len(view.trajectories[0]) - 1, j), action[:j])
                       for j in range(len(action))]
            targets = [request.options.index(action[j]) for j, request in enumerate(queries)]
            _, probabilities, _ = self._selected_statistics(view, hidden, queries, targets,
                                                           accuracy=False)
            rows.append(probabilities.sum() if any(len(q.options) > 1 for q in queries)
                        else hidden.sum() * 0)
        return torch.stack(rows)

    @torch.no_grad()
    def act(self, memory: TraceMemory, spaces: Sequence[ActionSpace], *,
            use_cache: bool = True) -> list[tuple[str, ...]]:
        """Greedy legal projection; Flow still samples its internal CTMC path."""
        return self._act(memory, spaces, use_cache=use_cache, sample=False)[0]

    @torch.no_grad()
    def sample(self, memory: TraceMemory, spaces: Sequence[ActionSpace], *,
               use_cache: bool = True) -> tuple[list[tuple[str, ...]], Tensor]:
        """Sample complete actions and their mode-specific scores.

        Autoregressive scores are action log probabilities. Flow scores are sums
        of endpoint slot log posteriors, not action likelihoods or an NLL metric.
        """
        actions, probabilities = self._act(memory, spaces, use_cache=use_cache, sample=True)
        return actions, torch.stack(probabilities)

    def _act(self, memory: TraceMemory, spaces: Sequence[ActionSpace], *,
             use_cache: bool, sample: bool) -> tuple[list[tuple[str, ...]], list[Tensor]]:
        if len(spaces) != len(memory.trajectories):
            raise ProtocolError('inference batch size mismatch')
        if any(s != t[-1].space for s, t in zip(spaces, memory.trajectories, strict=True)):
            raise ProtocolError('action space does not match current observation')
        result: list[tuple[str, ...]] = [()] * len(spaces)
        probabilities = [memory.summaries.new_zeros((), dtype=torch.float32) for _ in spaces]
        active = [index for index, space in enumerate(spaces) if not space.terminal]
        if not active:
            return result, probabilities
        # Assemble completed history actions in one encoder call, then append
        # each variable-length prefix with the same batched Trace primitive.
        requests: list[tuple[int, PolicyStep, tuple[str, ...]]] = []
        locations: list[tuple[int, int]] = []
        completed: list[dict[int, Tensor]] = [dict() for _ in spaces]
        for index in active:
            for timestep, step in enumerate(memory.trajectories[index][:-1]):
                assert step.action is not None
                requests.append((memory.scene_indices[index][timestep], step, step.action))
                locations.append((index, timestep))
        if requests:
            components, roles = self._action_components_many(memory, requests)
            for (index, timestep), value in zip(
                locations, self.action_encoder(components, roles).unbind(0), strict=True,
            ):
                completed[index][timestep] = value
        inputs = [self._sequence_row(memory, index, (), completed[index])[0] for index in active]
        for input_row in inputs:
            self._check_trace_length(len(input_row))
        caches: list[TraceState] = []
        if use_cache and not self.training:
            caches = [self.trace.new_cache() for _ in active]
            outputs = self.trace.incremental_batch([row[None] for row in inputs], caches)
            hidden = torch.cat([row[:, -1] for row in outputs])
        else:
            padded = _pad_rows(inputs)
            lengths = torch.tensor([len(row) for row in inputs], device=self.device)
            padding = torch.arange(padded.shape[1], device=self.device)[None] >= lengths[:, None]
            output = self.trace(padded, padding)
            hidden = output[torch.arange(len(active), device=self.device), lengths - 1]
        from policy.inference_decode import decode_actions
        decoded, log_probs = decode_actions(
            self, memory, [memory.scene_indices[index][-1] for index in active], hidden,
            sample=sample, generators=[None] * len(active))
        for row, index in enumerate(active):
            result[index], probabilities[index] = decoded[row], log_probs[row]
        return result, probabilities

    def _decode_action(self, memory: TraceMemory, context_length: int,
                       cache: TraceState | None, hidden: Tensor | None) -> tuple[str, ...]:
        if hidden is None:
            inputs, _ = self._sequence_row(memory, 0, ())
            hidden = self.trace(inputs[None], torch.zeros((1, len(inputs)), dtype=torch.bool,
                                                        device=self.device))
        return self._decode_complete_action(memory, context_length, cache, hidden, sample=False)[0]

    def _decode_complete_action(self, memory: TraceMemory, context_length: int,
                                cache: TraceState | None, hidden: Tensor, *,
                                sample: bool) -> tuple[tuple[str, ...], Tensor]:
        if self.flow_head is not None:
            from policy.flow_policy import decode_flow_actions
            result = decode_flow_actions(self, memory, [memory.scene_indices[0][-1]], hidden[:, -1],
                                         sample=sample, generators=[None])
            return result.actions[0], result.endpoint_scores[0]
        step = memory.trajectories[0][-1]
        scene = memory.scene_indices[0][-1]
        structure = step.structure or step.space.structure
        cursor = structure.start()
        prefix: tuple[str, ...] = ()
        query = self.action_head.context(hidden[0, -1])
        objects = self.action_head.objects(memory.objects[scene])
        prepared_read = self.action_head.prepare_read(objects)
        operations = self.action_head.operations.weight.to(query.dtype)
        table = torch.cat((operations, objects.to(query.dtype)), dim=0) if len(objects) else operations
        token_indices = memory.token_indices[scene]
        log_probability = query.sum() * 0
        selection: tuple[tuple[str, ...], Tensor] | None = None
        while options := structure.choices(cursor):
            crystal = memory.crystals[scene] if memory.crystals else None
            if crystal is not None and prefix == ('choose_option',):
                query = self.action_head.read_prepared(query, prepared_read, 'source')
                token, probability = self.crystal_head.decode(query, crystal, sample=sample)
                log_probability = log_probability + probability
                cursor = structure.advance(cursor, token)
                prefix += (token,)
                continue
            selecting = bool(prefix and prefix[0] == 'select_cards')
            if not selecting:
                query = self.action_head.read_prepared(query, prepared_read, action_role(prefix))
            if len(options) == 1:
                token = options[0]
            else:
                if selecting:
                    if selection is None:
                        all_options = ('finish', *(ref for ref, _ in structure.candidates or ()))
                        selection_query = self.action_head.read_prepared(query, prepared_read,
                                                                          'selected')
                        candidates = table[torch.tensor([token_indices[token] for token in all_options],
                                                         device=query.device)]
                        selection = all_options, self.action_head.scores(selection_query, candidates)
                    all_options, all_scores = selection
                    indices = torch.tensor([all_options.index(token) for token in options],
                                           device=all_scores.device)
                    logits = all_scores.index_select(0, indices)
                else:
                    candidates = table[torch.tensor([token_indices[token] for token in options],
                                                     device=query.device)]
                    logits = self.action_head.scores(query, candidates)
                log_probs = action_log_softmax(logits.float())
                index = int(torch.multinomial(log_probs.exp(), 1)) if sample else int(
                    greedy_argmax(logits[None], [structure.greedy_ranks(cursor)])[0])
                token = options[index]
                log_probability = log_probability + log_probs[index]
            if not selecting:
                query = self.action_head.advance(query, table[token_indices[token]])
            cursor = structure.advance(cursor, token)
            prefix += (token,)
        structure.complete_command(cursor, revision=step.space.revision)
        return prefix, log_probability

    @torch.no_grad()
    def act_trajectory(self, memory: TraceMemory, trajectory: int = 0, *,
                       use_cache: bool = True) -> list[tuple[str, ...]]:
        """Decode each decision against completed demonstration history.

        All KV state belongs to this call. Predicted actions are discarded before
        appending teacher actions so a wrong prediction cannot alter later inputs.
        """
        if type(trajectory) is not int or not 0 <= trajectory < len(memory.trajectories):
            raise ProtocolError('invalid trajectory index')
        steps = memory.trajectories[trajectory]
        result: list[tuple[str, ...]] = []
        if not use_cache or self.training:
            for t, step in enumerate(steps):
                if step.space.terminal:
                    result.append(())
                    continue
                view = memory.prefix(trajectory, t + 1)
                inputs, _ = self._sequence_row(view, 0, ())
                result.append(self._decode_action(view, len(inputs), None, None))
            return result
        cache = self.trace.new_cache()
        # Resolve teacher actions against their original Scene in one batch.
        requests = [(memory.scene_indices[trajectory][t], step, step.action)
                    for t, step in enumerate(steps[:-1])
                    if not step.space.terminal and step.action is not None
                    and not steps[t + 1].space.terminal]
        previous_actions: list[Tensor] = []
        if requests:
            components, roles = self._action_components_many(memory, requests)
            previous_actions = list(self.action_encoder(components, roles).unbind(0))
        for t, step in enumerate(steps):
            if step.space.terminal:
                result.append(())
                continue
            scene = memory.scene_indices[trajectory][t]
            summary = memory._summary_rows[scene]
            previous = self.start_action if t == 0 else previous_actions[t - 1]
            inputs = self.decision_fusion(torch.cat((summary, previous[None].to(summary.dtype)), -1))
            self._check_trace_length(cache.length + 1)
            hidden = self.trace.incremental(inputs[None], cache)
            result.append(self._decode_action(memory.prefix(trajectory, t + 1), cache.length,
                                              None, hidden))
        return result

    def save_pretrained(self, directory: str | Path) -> None:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        config = self.policy_config.to_dict()
        config.update(architecture=('scene-trace-flow-v1' if self.flow_head is not None
                                    else 'scene-trace-v16'), tensor_schema=schema_fingerprint(),
                      trace_backbone=self.policy_config.trace_metadata())
        if self.flow_head is not None:
            config['flow_contract'] = FLOW_CONTRACT
        (path / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
        torch.save(self.state_dict(), path / 'model.pt')

    @classmethod
    def from_pretrained(cls, directory: str | Path) -> 'SceneTracePolicy':
        path = Path(directory)
        raw: dict[str, Any] = json.loads((path / 'config.json').read_text())
        expected_trace = trace_backbone_config(
            raw.get('trace_backend', 'sdpa'), heads=raw.get('gdn2_heads', 8),
            key_dimension=raw.get('gdn2_key_dimension', 32),
            value_dimension=raw.get('gdn2_value_dimension', 32),
            chunk_size=raw.get('gdn2_chunk_size', 32))
        architecture = raw.pop('architecture', None)
        mode = raw.get('action_mode', 'autoregressive')
        expected_architecture = 'scene-trace-flow-v1' if mode == 'flow' else 'scene-trace-v16'
        if mode == 'flow' and raw.pop('flow_contract', None) != FLOW_CONTRACT:
            raise ProtocolError('incompatible discrete Flow checkpoint contract')
        if architecture != expected_architecture or (
            raw.pop('tensor_schema', None) != schema_fingerprint()
        ) or (
            raw.pop('trace_backbone', None) != expected_trace
        ):
            raise ProtocolError('incompatible Scene/Trace checkpoint')
        for name, default in (('trace_backend', 'sdpa'), ('gdn2_heads', 8),
                              ('gdn2_key_dimension', 32), ('gdn2_value_dimension', 32),
                              ('gdn2_chunk_size', 32), ('action_heads', 0),
                              ('action_mode', 'autoregressive'), ('flow_layers', 2),
                              ('flow_steps', 16), ('flow_beam_width', 8), ('flow_schedule', 'linear')):
            raw.setdefault(name, default)
        if set(raw) != {field.name for field in fields(SceneTraceConfig)}:
            raise ProtocolError('incompatible Scene/Trace configuration fields')
        vocab = raw.pop('vocabulary')
        raw['vocabulary'] = Vocabulary(
            {k: tuple(v) for k, v in vocab['categories'].items()}, tuple(vocab['relations']),
            vocab['protocol'], vocab['game_build'], vocab.get('catalog_fingerprint'))
        model = cls(SceneTraceConfig(**raw))
        model.load_state_dict(torch.load(path / 'model.pt', weights_only=True, map_location='cpu'))
        return model


@dataclass(frozen=True)
class _SessionDecision:
    # Retain logical history and weight-version-local encodings for prefix crop.
    step: TraceStep
    action: Tensor
    value: Tensor
    map_version: MapVersion | None
    flow_fallback: bool = False


class PolicySession:
    """An independent game's history and random stream over frozen model weights."""

    def __init__(self, model: SceneTracePolicy, *, precision: str | None = None,
                 seed: int = 0) -> None:
        self.model = model
        self.precision = precision
        if precision is not None and precision not in ('fp32', 'bf16'):
            raise ValueError('inference precision must be fp32 or bf16')
        self.generator = torch.Generator(device='cpu').manual_seed(seed)
        self._cache: TraceState | None = None
        self._weight_signature: tuple[object, ...] | None = None
        self._map_version: MapVersion | None = None
        self._terminal = False
        self._previous_action: Tensor | None = None
        self._value: Tensor | None = None
        self._history: list[_SessionDecision] = []
        self._flow_fallback_count = 0

    @property
    def history_length(self) -> int:
        return 0 if self._cache is None else self._cache.length

    @property
    def value(self) -> Tensor | None:
        """Pre-action V from the last committed decision; terminal calls retain it."""
        return self._value

    @property
    def flow_fallback_count(self) -> int:
        """Committed deterministic grammar completions in the retained session."""
        return self._flow_fallback_count

    def reset(self) -> None:
        """Start a new game without carrying over its history or pending action."""
        self._cache = None
        self._weight_signature = None
        self._map_version = None
        self._terminal = False
        self._previous_action = None
        self._value = None
        self._history.clear()
        self._flow_fallback_count = 0

    @torch.no_grad()
    def crop(self, length: int) -> None:
        """Retain a decision prefix and its last action for the next fused input.

        GDN replays retained fused inputs; their boundary action information is
        already embedded. Random draws are not rewound when explicitly branching.
        """
        if type(length) is not int or not 0 <= length <= self.history_length:
            raise ProtocolError('session crop requires a retained decision prefix length')
        if length == 0:
            self.reset()
            return
        assert self._cache is not None
        precision = self.precision or self.model.inference_precision
        with torch.inference_mode(), torch.autocast(self.model.device.type, dtype=torch.bfloat16,
                                                   enabled=precision == 'bf16'):
            if self._weight_signature != self._model_signature():
                raise ProtocolError('stale Trace cache; policy model weights or execution settings changed')
            self._cache.crop(length)
        del self._history[length:]
        self._flow_fallback_count = sum(step.flow_fallback for step in self._history)
        previous = self._history[-1]
        self._previous_action, self._value = previous.action, previous.value
        self._map_version = previous.map_version
        self._terminal = False

    def _model_signature(self) -> tuple[object, ...]:
        device = self.model.device.type
        return (self.model.scene.loops, torch.is_autocast_enabled(device),
                torch.get_autocast_dtype(device),
                tuple((id(value), value._version, value.device, value.dtype)
                      for value in (*self.model.parameters(), *self.model.buffers())))

    def act(self, observation: Observation, space: ActionSpace) -> tuple[str, ...]:
        """Greedy legal projection; Flow's internal path uses the owned random stream."""
        actions, _ = self.act_batch([self], [observation], [space])
        return actions[0]

    def sample(self, observation: Observation, space: ActionSpace) -> tuple[tuple[str, ...], Tensor]:
        """Sample a command; Flow returns an endpoint score, never an action likelihood."""
        actions, probabilities = self.act_batch([self], [observation], [space], sample=True)
        return actions[0], probabilities[0]

    @staticmethod
    @torch.no_grad()
    def act_batch(sessions: Sequence['PolicySession'], observations: Sequence[Observation],
                  spaces: Sequence[ActionSpace], *, sample: bool = False,
                  ) -> tuple[list[tuple[str, ...]], Tensor]:
        """Advance independent games atomically, sharing each neural stage.

        Random generators and committed histories are owned by sessions, never
        by batch rows. A failed batch restores every participant, including new
        caches and random draws consumed before a later stage failed.
        The second return is an endpoint score in Flow mode; callers must not
        interpret it as a complete-action log probability or report it as NLL.
        """
        if len(sessions) != len(observations) or len(sessions) != len(spaces):
            raise ProtocolError('inference batch size mismatch')
        if not sessions:
            return [], torch.empty(0, dtype=torch.float32)
        if len({id(session) for session in sessions}) != len(sessions):
            raise ProtocolError('a session can occur only once in an inference batch')
        model = sessions[0].model
        precision = sessions[0].precision or model.inference_precision
        if precision not in ('fp32', 'bf16'):
            raise ValueError('inference precision must be fp32 or bf16')
        if any(session.model is not model or
               (session.precision or model.inference_precision) != precision for session in sessions):
            raise ProtocolError('an inference batch requires one model and execution precision')
        if any(module.training for module in model.modules()):
            raise ProtocolError('policy session requires eval mode')
        if any(session._terminal for session in sessions):
            raise ProtocolError('terminal policy session cannot accept another observation')
        snapshots = [(session._cache, session._weight_signature, session._map_version,
                      session._terminal, session._previous_action, session._value, len(session._history),
                      session.generator.get_state(), session._flow_fallback_count) for session in sessions]
        actions: list[tuple[str, ...]] = [()] * len(sessions)
        probabilities = torch.zeros(len(sessions), dtype=torch.float32, device=model.device)
        with torch.inference_mode(), torch.autocast(model.device.type, dtype=torch.bfloat16,
                                                   enabled=precision == 'bf16'):
            signature = sessions[0]._model_signature()
            for session in sessions:
                if session._cache is not None and signature != session._weight_signature:
                    raise ProtocolError('stale Trace cache; policy model weights or execution settings changed')
            active = []
            for index, (observation, space) in enumerate(zip(observations, spaces, strict=True)):
                if space.terminal:
                    if terminal_result(observation, model.vocabulary) is None:
                        raise ProtocolError('terminal observation lacks retained outcome')
                else:
                    active.append(index)
            try:
                with ExitStack() as transactions:
                    caches: list[TraceState] = []
                    for index in active:
                        session = sessions[index]
                        if session._cache is None:
                            session._cache = model.trace.new_cache()
                        caches.append(session._cache)
                        transactions.enter_context(session._cache.transaction())
                    if active:
                        memory = model.encode(
                            [[TraceStep(observations[index], spaces[index])] for index in active],
                            map_versions=[sessions[index]._map_version for index in active])
                        scenes = [row[0] for row in memory.scene_indices]
                        summaries = torch.stack([memory._summary_rows[scene][0] for scene in scenes])
                        previous_rows = []
                        for index in active:
                            action = sessions[index]._previous_action
                            previous_rows.append(model.start_action if action is None else action)
                        previous = torch.stack(previous_rows)
                        fused = model.decision_fusion(torch.cat((summaries, previous.to(summaries.dtype)), -1))
                        inputs = [row[None, None] for row in fused.unbind(0)]
                        for cache, values in zip(caches, inputs, strict=True):
                            model._check_trace_length(cache.length + values.shape[1])
                        hidden = model.trace.incremental_batch(inputs, caches)
                        contexts = torch.cat([row[:, -1] for row in hidden])
                        generators = [sessions[index].generator for index in active]
                        if model.flow_head is not None:
                            from policy.flow_policy import decode_flow_actions
                            flow = decode_flow_actions(model, memory, scenes, contexts,
                                                       sample=sample, generators=generators)
                            decoded, log_probs, fallbacks = flow.actions, flow.endpoint_scores, flow.fallbacks
                        else:
                            from policy.inference_decode import decode_actions
                            decoded, log_probs = decode_actions(
                                model, memory, scenes, contexts, sample=sample, generators=generators)
                            fallbacks = (False,) * len(active)
                        requests = [(scene, memory.trajectories[row][0], action)
                                    for row, (scene, action) in enumerate(zip(scenes, decoded, strict=True))]
                        components, roles = model._action_components_many(memory, requests)
                        encoded = model.action_encoder(components, roles)
                        values = model.value_head(torch.cat([row[:, -1] for row in hidden])).float()
                        probabilities[torch.tensor(active, device=model.device)] = log_probs
                        for row, index in enumerate(active):
                            actions[index] = decoded[row]
                            sessions[index]._previous_action = encoded[row]
                            sessions[index]._value = values[row]
                            sessions[index]._map_version = memory.map_versions[row]
                            sessions[index]._history.append(_SessionDecision(
                                TraceStep(observations[index], spaces[index], decoded[row]),
                                encoded[row], values[row], memory.map_versions[row], fallbacks[row]))
                            sessions[index]._flow_fallback_count += int(fallbacks[row])
                            sessions[index]._weight_signature = signature
                    for index, space in enumerate(spaces):
                        sessions[index]._terminal = space.terminal
            except BaseException:
                # Cancellation must restore RNG and newly allocated caches too;
                # the original exception is always propagated to the caller.
                for session, (previous_cache, weight_signature, version, terminal, previous_action, value, history, random_state, fallback_count) in zip(
                    sessions, snapshots, strict=True,
                ):
                    session._cache, session._weight_signature = previous_cache, weight_signature
                    session._map_version, session._terminal = version, terminal
                    session._previous_action, session._value = previous_action, value
                    del session._history[history:]
                    session.generator.set_state(random_state)
                    session._flow_fallback_count = fallback_count
                raise
        return actions, probabilities


def _map_version(observation: Observation) -> str | None:
    """Compare public topology by coordinates, excluding dynamic visit flags and refs."""
    nodes = [e for e in observation.entities if e.entity_type == 'map_node']
    if not nodes:
        return None
    names = {e.ref: (str(e.numbers['row'].value), str(e.numbers['col'].value)) for e in nodes}
    context = next(e for e in observation.entities if e.entity_type == 'context')
    payload = (
        str(context.numbers['act'].value),
        sorted((names[e.ref], e.categories, {k: asdict(v) for k, v in e.numbers.items()
                                          if k not in {'visited', 'current'}}) for e in nodes),
        sorted((names[r.source], names[r.target]) for r in observation.relations
               if r.kind == 'map_edge'),
    )
    return json.dumps(payload, sort_keys=True, default=str)
