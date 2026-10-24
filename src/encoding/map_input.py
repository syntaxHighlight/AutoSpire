"""Deterministic map visibility conversion on existing vocabulary-bound arrays.

The returned version is a proposed state: online callers commit it only after a
successful decision. No learned vectors or transport references enter the version.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
import torch
from torch import Tensor

from encoding.array_kernels import map_selection
from encoding.arrays import ArrayDecimal, ArrayGroup, ArrayNumber, ArraySceneInput
from encoding.scene_input import BLOCK_ORDER, BlockStatus
from encoding.tensors import Vocabulary
from game.observation import ProtocolError
from game.wire import Availability

type MapNode = tuple[str, tuple[int, ...], tuple[tuple[str, tuple[int, ...]], ...]]


@dataclass(frozen=True)
class MapVersion:
    """Visible static structure, compared directly without serialization or hashing."""

    act: tuple[int, int]
    nodes: tuple[MapNode, ...]
    edges: tuple[tuple[MapNode, str, MapNode], ...]


@dataclass(frozen=True)
class PreparedMapInput:
    """A CPU layout bound to its original scene, legal refs and preceding map."""

    source: ArraySceneInput
    previous: MapVersion | None
    required_refs: tuple[str, ...]
    scene: ArraySceneInput
    version: MapVersion | None


@dataclass(frozen=True)
class CachedMapInput:
    """History-independent layouts, reusable after slicing or reordering scenes.

    The complete source is retained because any scene can start a new trace or
    follow a different static map version. No sampled action labels enter this
    cache: required refs come from the complete legal action structure.
    """

    source: ArraySceneInput
    required_refs: tuple[str, ...]
    version: MapVersion | None
    repeated_scene: ArraySceneInput


def map_version(item: ArraySceneInput, vocabulary: Vocabulary) -> MapVersion | None:
    """Compare visible static content, including availability and attachments.

    References and dynamic visit flags are excluded. Decode columns once on CPU;
    per-node tensor indexing and JSON/SHA are unnecessary for structural equality.
    """
    if item.vocabulary_fingerprint != vocabulary.fingerprint():
        raise ProtocolError('array vocabulary fingerprint mismatch')
    if not len(item.map_indices):
        return None
    context = item.groups['context'].numbers['act']
    assert isinstance(context, ArrayNumber)
    act = (int(context.status[0]), int(context.values[0]))
    block_ids = item.block_ids.tolist()
    names: dict[int, MapNode] = {}
    for kind, group in item.groups.items():
        locations = group.locations.tolist()
        map_rows = [(row, location) for row, location in enumerate(locations)
                    if block_ids[location] == len(BLOCK_ORDER)]
        if not map_rows:
            continue
        categories = group.categories.tolist()
        columns: list[tuple[str, list[list[int]]]] = []
        for field, number in sorted(group.numbers.items()):
            if kind == 'map_node' and field in {'visited', 'current'}:
                continue
            if isinstance(number, ArrayNumber):
                values = [number.status.tolist(), number.values.tolist()]
            else:
                values = [number.status.tolist(), *number.coefficient.T.tolist(),
                          number.sign.tolist(), number.scale.tolist()]
            columns.append((field, values))
        for row, location in map_rows:
            names[location] = (kind, tuple(categories[row]), tuple(
                (field, tuple(column[row] for column in values)) for field, values in columns))
    edges = tuple(sorted((names[source], vocabulary.relations[kind], names[target])
                         for source, kind, target in item.relations.tolist()
                         if source in names and target in names))
    return MapVersion(act, tuple(sorted(names.values())), edges)


def prepare_map_input(item: ArraySceneInput, vocabulary: Vocabulary,
                      previous: MapVersion | None, *, required_refs: Sequence[str] = ()
                      ) -> PreparedMapInput:
    scene, version = scene_map_input(item, vocabulary, previous, required_refs=required_refs)
    return PreparedMapInput(item, previous, tuple(required_refs), scene, version)


def cache_map_input(item: ArraySceneInput, vocabulary: Vocabulary, *,
                    required_refs: Sequence[str] = ()) -> CachedMapInput:
    """Compute both possible map layouts once, independently of trace history."""
    version = map_version(item, vocabulary)
    repeated = item if version is None else _repeated_map_input(item, required_refs)
    return CachedMapInput(item, tuple(required_refs), version, repeated)


def prepare_cached_map_input(cached: CachedMapInput,
                             previous: MapVersion | None) -> PreparedMapInput:
    """Select a cached layout using the actual preceding scene's map version."""
    repeated = cached.version is not None and cached.version == previous
    scene = cached.repeated_scene if repeated else cached.source
    version = previous if cached.version is None or repeated else cached.version
    return PreparedMapInput(cached.source, previous, cached.required_refs, scene, version)


def _select_number(number: ArrayNumber | ArrayDecimal, rows: Tensor
                   ) -> ArrayNumber | ArrayDecimal:
    if isinstance(number, ArrayNumber):
        return ArrayNumber(number.values[rows], number.status[rows])
    return ArrayDecimal(number.coefficient[rows], number.sign[rows], number.scale[rows],
                        number.status[rows])


def scene_map_input(item: ArraySceneInput, vocabulary: Vocabulary,
                    previous_version: MapVersion | None, *, required_refs: Sequence[str] = ()
                    ) -> tuple[ArraySceneInput, MapVersion | None]:
    """Keep a static map on updates, otherwise retain current and legal map roots.

    This converts deterministic CPU arrays directly. It preserves exact field
    columns, vocabulary IDs, source ordering, ownership subtrees and relations
    between retained objects. Callers obtain legal references from their native
    action structure; they remain addressable for scoring and action encoding.
    """
    version = map_version(item, vocabulary)
    if version is None or version != previous_version:
        return item, previous_version if version is None else version
    # Reuse the preceding structural value rather than retaining duplicate maps.
    version = previous_version
    return _repeated_map_input(item, required_refs), version


def _repeated_map_input(item: ArraySceneInput, required_refs: Sequence[str]) -> ArraySceneInput:
    group = item.groups['map_node']
    current = group.numbers['current']
    assert isinstance(current, ArrayNumber)
    required = set(required_refs)
    retained = np.fromiter((ref in required for ref in item.references), dtype=np.bool_,
                           count=len(item.references))
    retained[group.locations.numpy()] |= (
        (current.status.numpy() == int(Availability.KNOWN)) & (current.values.numpy() == 1))
    keep_array, selected_array, positions_array, edges_array = map_selection(
        item.block_ids.numpy(), item.map_indices.numpy(), retained, item.relations.numpy(),
        len(BLOCK_ORDER))
    keep = torch.from_numpy(keep_array)
    selected = torch.from_numpy(selected_array)
    positions = torch.from_numpy(positions_array)
    groups = {}
    for kind, source in item.groups.items():
        # Map pruning usually leaves every non-map group and its positions
        # intact. Preserve those exact columns instead of indexing each field.
        if torch.equal(positions[source.locations], source.locations):
            groups[kind] = source
            continue
        rows = keep[source.locations]
        groups[kind] = ArrayGroup(positions[source.locations[rows]], source.categories[rows],
                                  {field: _select_number(number, rows)
                                   for field, number in source.numbers.items()})
    edges = torch.from_numpy(edges_array)
    states = item.block_states.clone()
    states[len(BLOCK_ORDER)] = list(BlockStatus).index(BlockStatus.NO_UPDATE)
    return replace(
        item, references=tuple(item.references[index] for index in selected.tolist()), groups=groups,
        relations=edges, block_states=states, block_ids=item.block_ids[selected],
        record_indices=positions[item.record_indices],
        map_indices=positions[item.map_indices[keep[item.map_indices]]],
        attachment_indices=positions[item.attachment_indices],
    )
