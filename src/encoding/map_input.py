"""Deterministic map visibility conversion on existing vocabulary-bound arrays.

The returned version is a proposed state: online callers commit it only after a
successful decision. No learned vectors or transport references enter the version.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace

import torch
from torch import Tensor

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
    group = item.groups['map_node']
    current = group.numbers['current']
    assert isinstance(current, ArrayNumber)
    required = set(required_refs)
    retained = {location for location, status, value in zip(
        group.locations.tolist(), current.status.tolist(), current.values.tolist(), strict=True,
    ) if item.references[location] in required or (
        status == int(Availability.KNOWN) and value == 1)}
    keep = item.block_ids != len(BLOCK_ORDER)
    roots = item.map_indices.tolist()
    for index, root in enumerate(roots):
        if root in retained:
            end = roots[index + 1] if index + 1 < len(roots) else len(keep)
            keep[root:end] = True
    selected = keep.nonzero().flatten()
    positions = torch.full((len(item.references),), -1, dtype=torch.int64)
    positions[selected] = torch.arange(len(selected))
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
    edges = item.relations[keep[item.relations[:, 0]] & keep[item.relations[:, 2]]].clone()
    edges[:, 0] = positions[edges[:, 0]]
    edges[:, 2] = positions[edges[:, 2]]
    states = item.block_states.clone()
    states[len(BLOCK_ORDER)] = list(BlockStatus).index(BlockStatus.NO_UPDATE)
    return replace(
        item, references=tuple(item.references[index] for index in selected.tolist()), groups=groups,
        relations=edges, block_states=states, block_ids=item.block_ids[selected],
        record_indices=positions[item.record_indices],
        map_indices=positions[item.map_indices[keep[item.map_indices]]],
        attachment_indices=positions[item.attachment_indices],
    ), version
