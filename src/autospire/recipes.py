"""Validated, read-only views of numeric embedding recipes."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from . import public_decision_pb as wire
from .json_types import JSONValue

if TYPE_CHECKING:
    from autospire.engine.native_frame import BorrowedFrame
    from autospire.engine.training_vocabulary import InstalledVocabulary

    from .public_decision_pb import DecisionRecipes as WireDecisionRecipes
    from .public_decision_pb import RecipeRows as WireRecipeRows
    from .representation.recipe_steps import ObservedSectionRows
    from .representation.vocabulary import EntityVocabulary


class RecipeError(ValueError):
    """A recipe frame violates its wire or identity contract."""


@dataclass(frozen=True, slots=True)
class RecipeVocabulary:
    message: wire.RecipeVocabulary | InstalledVocabulary
    table_size: int

    @classmethod
    def from_entities(
        cls, vocabulary: EntityVocabulary, canonical_parameters: dict[str, JSONValue] | None = None,
    ) -> RecipeVocabulary:
        definitions = vocabulary.definitions
        categories = sorted(vocabulary.categories, key=vocabulary.categories.__getitem__)
        if canonical_parameters is not None:
            metadata: set[str] = set()
            for declaration in canonical_parameters.values():
                values = declaration.get("value") if isinstance(declaration, dict) else None
                if isinstance(values, list):
                    for field in values:
                        if isinstance(field, dict):
                            for name in ("native_name", "native_type", "producer"):
                                value = field.get(name)
                                if isinstance(value, str):
                                    metadata.add("text:" + value)
            categories.extend(sorted(metadata - vocabulary.categories.keys()))
        tags = vocabulary.mechanism_tag_names
        plan = wire.RecipeVocabulary(
            definitions=sorted(definitions, key=definitions.__getitem__),
            categories=categories,
            mechanism_tags=list(tags),
            definition_tags=[wire.RecipeDefinitionTags(definition=definitions[key] - 1,
                                                       tags=[tag - 1 for tag in keys])
                             for key, keys in sorted(vocabulary.tag_ids_by_definition.items()) if keys],
        )
        plan.vocabulary_id = hashlib.sha256(b"autospire-recipe-v1\0" + plan.to_binary()).hexdigest()
        return cls(plan, 4096 + 3 + len(definitions) + len(categories) + len(tags))


type RecipeUnsignedColumn = NDArray[np.uint16] | NDArray[np.uint32]


@dataclass(frozen=True, slots=True, eq=False)
class RecipeRows:
    row_count: int
    offsets: RecipeUnsignedColumn
    indices: RecipeUnsignedColumn
    coefficients: NDArray[np.float32] | None
    coefficient_positions: NDArray[np.uint32] | None = None

    @property
    def parts(self) -> tuple[RecipeRows, ...]:
        return (self,)

    def _slice(self, start: int, end: int) -> RecipeRows:
        if start == 0 and end == self.row_count:
            return self
        offsets = self.offsets[start:end + 1]
        # Views keep the wire offsets. Term arrays start at this slice's first offset.
        origin = int(self.offsets[0])
        first, limit = int(offsets[0]), int(offsets[-1])
        terms = slice(first - origin, limit - origin)
        positions = self.coefficient_positions
        coefficients = self.coefficients
        if positions is not None:
            assert coefficients is not None
            if positions.size:
                explicit = slice(positions.searchsorted(first), positions.searchsorted(limit))
                positions = positions[explicit]
                coefficients = coefficients[explicit]
        elif coefficients is not None:
            coefficients = coefficients[terms]
        return RecipeRows(end - start, offsets, self.indices[terms], coefficients, positions)

    @classmethod
    def from_wire(cls, message: WireRecipeRows, table_size: int) -> RecipeRows:
        offsets_narrow = message.has_field("offsets_u16")
        indices_narrow = message.has_field("indices_u16")
        if (offsets_narrow and message.offsets_u32) or (indices_narrow and message.indices_u32):
            raise RecipeError("Recipe column has both 16-bit and 32-bit data")
        offset_data = message.offsets_u16 if offsets_narrow else message.offsets_u32
        index_data = message.indices_u16 if indices_narrow else message.indices_u32
        if len(offset_data) != (message.row_count + 1) * (2 if offsets_narrow else 4):
            raise RecipeError("Recipe offset length differs from row count")
        if len(index_data) % (2 if indices_narrow else 4):
            raise RecipeError("Recipe indices have a partial item")
        offsets = np.frombuffer(offset_data, dtype="<u2" if offsets_narrow else "<u4")
        indices = np.frombuffer(index_data, dtype="<u2" if indices_narrow else "<u4")
        if offsets[0] != 0 or int(offsets[-1]) != indices.size or np.any(offsets[1:] < offsets[:-1]):
            raise RecipeError("Recipe offsets must span the indices in nondecreasing order")
        if indices.size and int(indices.max()) >= table_size:
            raise RecipeError("Recipe index is outside the embedding table")

        positions = None
        has_coefficients = message.has_field("coefficients_f32")
        if message.has_field("coefficient_positions_u32"):
            data = message.coefficient_positions_u32
            if len(data) % 4:
                raise RecipeError("Recipe coefficient positions have a partial item")
            if not has_coefficients:
                raise RecipeError("Recipe coefficient positions require coefficients")
            positions = np.frombuffer(data, dtype="<u4")
            if positions.size and (int(positions[-1]) >= indices.size or np.any(positions[1:] <= positions[:-1])):
                raise RecipeError("Recipe coefficient positions must be strictly increasing and within the term count")

        coefficients = None
        if has_coefficients:
            count = indices.size if positions is None else positions.size
            if len(message.coefficients_f32) != count * 4:
                raise RecipeError("Recipe coefficient length differs from its term count")
            coefficients = np.frombuffer(message.coefficients_f32, dtype="<f4")
            if not np.isfinite(coefficients).all():
                raise RecipeError("Recipe coefficients must be finite")
            if positions is not None and np.any(coefficients == 1.0):
                raise RecipeError("Sparse recipe coefficients must be nonunit")
        return cls(message.row_count, offsets, indices, coefficients, positions)


@dataclass(frozen=True, slots=True, eq=False)
class SegmentedRecipeRows:
    """Flat ordered leaf views of the logical rows, including borrowed ranges."""

    row_count: int
    parts: tuple[RecipeRows, ...]


type RecipeRowGroup = RecipeRows | SegmentedRecipeRows


def _borrow_rows(rows: RecipeRowGroup, start: int, end: int) -> Iterator[RecipeRows]:
    offset = 0
    for part in rows.parts:
        boundary = offset + part.row_count
        if start < boundary and offset < end:
            yield part._slice(max(0, start - offset), min(part.row_count, end - offset))
        if end <= boundary:
            break
        offset = boundary


def _reuse_rows(
    current: RecipeRows, previous: RecipeRowGroup, ranges: Sequence[wire.RecipeReuse], row_count: int,
) -> SegmentedRecipeRows:
    parts: list[RecipeRows] = []
    after = supplied = 0
    for item in ranges:
        end_after = item.after_start + item.row_count
        end_before = item.before_start + item.row_count
        if not item.row_count or item.after_start < after or end_after > row_count or end_before > previous.row_count:
            raise RecipeError("Invalid recipe row reuse range")
        gap = item.after_start - after
        if gap:
            if supplied + gap > current.row_count:
                raise RecipeError("Recipe row reuse does not match supplied row count")
            parts.append(current._slice(supplied, supplied + gap))
            supplied += gap
        parts.extend(_borrow_rows(previous, item.before_start, end_before))
        after = end_after
    if supplied + row_count - after != current.row_count:
        raise RecipeError("Recipe row reuse does not match supplied row count")
    if supplied < current.row_count:
        parts.append(current._slice(supplied, current.row_count))
    return SegmentedRecipeRows(row_count, tuple(parts))


@dataclass(frozen=True, slots=True)
class RecipeRelation:
    source: int
    target: int
    kind: str
    position: int | None


@dataclass(frozen=True, slots=True)
class RecipeOperand:
    role: str
    kind: str
    value: int | str


@dataclass(frozen=True, slots=True)
class RecipeChoice:
    rows: tuple[int, ...]
    minimum: int
    maximum: int
    ordered: bool
    allow_repeated: bool
    cancelable: bool
    command_ordinal: int
    order_groups: tuple[int, ...]

    @classmethod
    def from_wire(cls, message: wire.RecipeChoiceRoute, row_count: int, ordinal: int) -> RecipeChoice:
        rows = tuple(message.rows)
        groups = tuple(message.order_groups)
        if (message.command_ordinal != ordinal or message.minimum > message.maximum
                or not message.allow_repeated and message.maximum > len(rows)
                or not rows and message.minimum > 0 or any(row >= row_count for row in rows)
                or groups and (len(groups) != len(rows) or not message.ordered)):
            raise RecipeError("Invalid recipe choice route")
        return cls(rows, message.minimum, message.maximum, message.ordered, message.allow_repeated,
                   message.cancelable, ordinal, groups)


@dataclass(frozen=True, slots=True)
class RecipeAction:
    operation: str
    command_ordinal: int
    operands: tuple[RecipeOperand, ...]
    choice: RecipeChoice | None


@dataclass(frozen=True, slots=True)
class RecipeRoutes:
    actions: Sequence[RecipeAction]
    choice: RecipeChoice | None

    @classmethod
    def from_wire(cls, message: wire.RecipeRouteDomain, row_count: int) -> RecipeRoutes:
        actions = []
        for ordinal, action in enumerate(message.actions):
            if not action.operation or action.command_ordinal != ordinal:
                raise RecipeError("Invalid recipe action route")
            operands = []
            for operand in action.operands:
                value = operand.value
                if (not operand.role or value is None or value.field == "row" and value.value >= row_count):
                    raise RecipeError("Invalid recipe action operand")
                operands.append(RecipeOperand(operand.role, value.field, value.value))
            choice = RecipeChoice.from_wire(action.choice, row_count, ordinal) if action.choice is not None else None
            actions.append(RecipeAction(action.operation, ordinal, tuple(operands), choice))
        choice = (RecipeChoice.from_wire(message.choice, row_count, len(actions))
                  if message.choice is not None else None)
        return cls(tuple(actions), choice)


@dataclass(frozen=True, slots=True, eq=False)
class DecisionRecipes:
    revision: str
    entities: RecipeRowGroup
    sections: tuple[tuple[str, int], ...]
    relations: Sequence[RecipeRelation]
    routes: RecipeRoutes | None = None
    native_observed: tuple[str, ObservedSectionRows] | None = None
    native_frame: BorrowedFrame | None = field(default=None, repr=False, compare=False)

    @classmethod
    def from_wire(
        cls, message: WireDecisionRecipes, *, revision: str, table_size: int,
        previous: DecisionRecipes | None = None,
    ) -> DecisionRecipes:
        if message.revision != revision:
            raise RecipeError("Recipe revision differs from the decision revision")
        if message.entities is None:
            raise RecipeError("Decision recipe entities are missing")
        supplied = RecipeRows.from_wire(message.entities, table_size)
        sections = tuple((section.collection, section.count) for section in message.sections)
        row_count = supplied.row_count
        if sections:
            names = {name for name, _ in sections}
            if "" in names or len(names) != len(sections):
                raise RecipeError("Recipe sections must have unique nonempty collection names")
            row_count = sum(count for _, count in sections)
        has_base = message.has_field("base_revision")
        topology = message.reused_topology
        if has_base != (bool(message.reused_rows) or topology is not None):
            raise RecipeError("Recipe base revision and reused data must be supplied together")
        entities: RecipeRowGroup = supplied
        if has_base:
            if (previous is None or not message.base_revision or message.base_revision == revision
                    or previous.revision != message.base_revision):
                raise RecipeError("Recipe reuse does not match the previous decision identity")
            if not sections:
                raise RecipeError("Recipe reuse requires logical section counts")
            entities = _reuse_rows(supplied, previous.entities, message.reused_rows, row_count)
        elif row_count != supplied.row_count:
            raise RecipeError("Recipe section counts differ from entity row count")
        relations: list[RecipeRelation] = []
        for edge in message.relations:
            if edge.source >= entities.row_count or edge.target >= entities.row_count:
                raise RecipeError("Recipe relation endpoint is outside the entity rows")
            if not edge.kind:
                raise RecipeError("Recipe relation kind is missing")
            position = edge.position if edge.position or edge.has_field("position") else None
            relations.append(RecipeRelation(edge.source, edge.target, edge.kind, position))
        if topology is not None:
            assert previous is not None
            start, end = topology.before_start, topology.before_start + topology.relation_count
            if not topology.relation_count or end > len(previous.relations) or topology.after_start > len(relations):
                raise RecipeError("Recipe topology reference is outside the relation rows")
            delta = topology.row_delta
            reused = []
            for edge in previous.relations[start:end]:
                source, target = edge.source + delta, edge.target + delta
                if edge.kind != "map_child" or not (0 <= source < row_count and 0 <= target < row_count):
                    raise RecipeError("Invalid reused recipe topology edge")
                reused.append(edge if not delta else RecipeRelation(source, target, edge.kind, edge.position))
            relations[topology.after_start:topology.after_start] = reused
        routes = RecipeRoutes.from_wire(message.routes, entities.row_count) if message.routes is not None else None
        return cls(revision, entities, sections, tuple(relations), routes)
