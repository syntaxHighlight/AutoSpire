"""Validated policy input records and deterministic preparation before model execution."""

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, replace

from encoding.arrays import ArraySceneInput
from encoding.map_input import (
    CachedMapInput,
    MapVersion,
    PreparedMapInput,
    prepare_cached_map_input,
    prepare_map_input,
)
from encoding.prepared import PreparedSceneInput
from encoding.scene_input import SceneInput, SceneInputAdapter, SceneRecord
from encoding.vocabulary import Vocabulary
from game.action_structure import ACTION_SYMBOLS as SYMBOLS
from game.action_structure import ActionStructure, DemonstrationPath
from game.actions import ActionSpace
from game.observation import Observation, ProtocolError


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
    if step.prepared is not None:
        step.prepared.validate_scene(scene)
    if (step.prepared is not None and
            step.prepared.vocabulary_fingerprint == vocabulary.fingerprint()):
        step.prepared.validate_vocabulary(vocabulary)
        arrays = ArraySceneInput.from_prepared(scene, step.prepared)
    else:
        arrays = ArraySceneInput.from_scene(scene, vocabulary)
    assert bound.structure is not None and bound.reference_table is not None
    return ArrayTraceStep(bound.space, bound.action, bound.structure, bound.demonstration,
                          bound.reference_table, arrays, _map_version(step.observation), step.terminal_outcome)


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
