"""Deterministic map visibility conversion on existing vocabulary-bound arrays.

The returned version is a proposed state: online callers commit it only after a
successful decision. No learned vectors or transport references enter the version.
"""

import hashlib
import json
from collections.abc import Sequence
from dataclasses import replace

import torch
from torch import Tensor

from encoding.arrays import ArrayDecimal, ArrayGroup, ArrayNumber, ArraySceneInput
from encoding.scene_input import BLOCK_ORDER, BlockStatus
from encoding.tensors import Vocabulary
from game.observation import ProtocolError
from game.wire import Availability


def map_version(item: ArraySceneInput, vocabulary: Vocabulary) -> str | None:
    """Identify the visible static map, including availability and current Act.

    Coordinates are semantic fields, with availability separate from the numeric
    storage placeholder. Ref renaming and dynamic visit/current flags cannot
    create a map update. The input must still contain the complete visible map.
    """
    if item.vocabulary_fingerprint != vocabulary.fingerprint():
        raise ProtocolError('array vocabulary fingerprint mismatch')
    if not len(item.map_indices):
        return None
    context = item.groups['context'].numbers['act']
    assert isinstance(context, ArrayNumber)
    act = (int(context.status[0]), int(context.values[0]))
    names: dict[int, str] = {}
    for kind, group in item.groups.items():
        for row, location in enumerate(group.locations.tolist()):
            if int(item.block_ids[location]) != len(BLOCK_ORDER):
                continue
            fields: list[tuple[object, ...]] = []
            for field, number in sorted(group.numbers.items()):
                if kind == 'map_node' and field in {'visited', 'current'}:
                    continue
                if isinstance(number, ArrayNumber):
                    fields.append((field, int(number.status[row]), int(number.values[row])))
                else:
                    coefficient = (int(number.coefficient[row, 0]), int(number.coefficient[row, 1]))
                    fields.append((field, int(number.status[row]), coefficient,
                                   int(number.sign[row]), int(number.scale[row])))
            names[location] = json.dumps((kind, group.categories[row].tolist(), fields))
    edges = sorted((names[source], vocabulary.relations[kind], names[target])
                   for source, kind, target in item.relations.tolist()
                   if source in names and target in names)
    payload = json.dumps((act, sorted(names.values()), edges), sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def _select_number(number: ArrayNumber | ArrayDecimal, rows: Tensor
                   ) -> ArrayNumber | ArrayDecimal:
    if isinstance(number, ArrayNumber):
        return ArrayNumber(number.values[rows], number.status[rows])
    return ArrayDecimal(number.coefficient[rows], number.sign[rows], number.scale[rows],
                        number.status[rows])


def scene_map_input(item: ArraySceneInput, vocabulary: Vocabulary,
                    previous_version: str | None, *, required_refs: Sequence[str] = ()
                    ) -> tuple[ArraySceneInput, str | None]:
    """Keep a static map on updates, otherwise retain current and legal map roots.

    This converts deterministic CPU arrays directly. It preserves exact field
    columns, vocabulary IDs, source ordering, ownership subtrees and relations
    between retained objects. Callers obtain legal references from their native
    action structure; they remain addressable for scoring and action encoding.
    """
    version = map_version(item, vocabulary)
    if version is None or version != previous_version:
        return item, previous_version if version is None else version
    group = item.groups['map_node']
    current = group.numbers['current']
    assert isinstance(current, ArrayNumber)
    required = set(required_refs)
    retained = {int(location) for row, location in enumerate(group.locations.tolist())
                if item.references[location] in required or (
                    int(current.status[row]) == int(Availability.KNOWN)
                    and int(current.values[row]) == 1)}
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
