"""Public crystal board preparation and conditional integer-coordinate decisions."""
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from decimal import Decimal

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from encoding.arrays import ArrayDecimal, ArrayGroup, ArrayNumber, ArraySceneInput, batch_arrays
from encoding.compilation import compile_inference_function
from encoding.scene_encoder import SceneInputEncoder
from encoding.tensors import Vocabulary
from game.actions import ActionSpace

TOOLS = ('crystal_sphere_small', 'crystal_sphere_big')
CONTEXT = 'EVENT.CRYSTAL_SPHERE:minigame'
BOARD_SIZE = 11


@dataclass(frozen=True)
class CrystalLayout:
    fields: ArraySceneInput
    owners: Tensor
    cells: tuple[int, ...]
    coordinates: tuple[tuple[int, int], ...]
    width: int
    height: int
    targets: tuple[int, ...]
    references: tuple[str, ...]
    clicks: dict[str, tuple[int, int, int]]

    @property
    def resource_roots(self) -> tuple[int, ...]:
        cells = set(self.cells)
        return tuple(i for i, owner in enumerate(self.owners.tolist()) if i == owner and i not in cells)

    def interaction_count(self, channels: int) -> int:
        """Actual injected Scene rows; summary queries are added by Scene itself."""
        return channels + len(self.resource_roots)


def _select(item: ArraySceneInput, selected: list[int]) -> ArraySceneInput:
    indices = torch.tensor(selected, dtype=torch.long)
    positions = torch.full((len(item.references),), -1, dtype=torch.long)
    positions[indices] = torch.arange(len(indices))
    groups: dict[str, ArrayGroup] = {}
    for kind, group in item.groups.items():
        rows = positions[group.locations] >= 0
        if not rows.any():
            continue
        numbers: dict[str, ArrayNumber | ArrayDecimal] = {}
        for name, number in group.numbers.items():
            if isinstance(number, ArrayNumber):
                numbers[name] = ArrayNumber(number.values[rows], number.status[rows])
            else:
                numbers[name] = ArrayDecimal(number.coefficient[rows], number.sign[rows],
                                            number.scale[rows], number.status[rows])
        groups[kind] = ArrayGroup(positions[group.locations[rows]], group.categories[rows], numbers)
    edges = item.relations[(positions[item.relations[:, 0]] >= 0)
                           & (positions[item.relations[:, 2]] >= 0)].clone()
    edges[:, 0] = positions[edges[:, 0]]
    edges[:, 2] = positions[edges[:, 2]]
    def retained(rows: Tensor) -> Tensor:
        return positions[rows[positions[rows] >= 0]]
    return replace(item, references=tuple(item.references[i] for i in selected), groups=groups,
                   relations=edges, block_ids=item.block_ids[indices],
                   record_indices=retained(item.record_indices), map_indices=retained(item.map_indices),
                   attachment_indices=retained(item.attachment_indices))


def prepare_crystal(item: ArraySceneInput, vocabulary: Vocabulary,
                    space: ActionSpace) -> CrystalLayout | None:
    """Read only normalized public arrays; old replay references remain the wire API."""
    choices = item.groups.get('choice')
    if item.scene_type != 'event_choice' or choices is None:
        return None
    decoders = {field: {index: value for value, index in vocabulary.category_indices[field].items()}
                for field in ('choice:kind', 'choice:context', 'attribute:kind', 'attribute:source')
                if field in vocabulary.category_indices}
    records = [(location, decoders['choice:kind'][kind], decoders['choice:context'][context])
               for location, (kind, _, context) in zip(choices.locations.tolist(),
                                                       choices.categories.tolist(), strict=True)]
    board = [(location, TOOLS.index(kind)) for location, kind, context in records
             if kind in TOOLS and context == CONTEXT]
    if not board:
        return None
    attributes = item.groups['attribute']
    amounts = attributes.numbers['amount']
    assert isinstance(amounts, ArrayDecimal)
    attributes_by_location: dict[int, tuple[str, str, int, Decimal]] = {}
    for row, location in enumerate(attributes.locations.tolist()):
        kind, source = attributes.categories[row].tolist()
        low, high = amounts.coefficient[row].tolist()
        coefficient = high * 10**15 + low
        value = Decimal((int(amounts.sign[row]) == 0, tuple(map(int, str(coefficient))),
                         -int(amounts.scale[row])))
        attributes_by_location[location] = (decoders['attribute:kind'][kind],
                                            decoders['attribute:source'][source],
                                            int(amounts.status[row]), value)
    relation = vocabulary.relations.index('attribute_of')
    children: dict[int, list[int]] = {}
    for source, kind, target in item.relations.tolist():
        if kind == relation:
            children.setdefault(target, []).append(source)
    cells: dict[tuple[int, int], int] = {}
    clicks: dict[str, tuple[int, int, int]] = {}
    for location, tool in board:
        # The executor emits both tool choices from the same public cell stats.
        # Small is the sole field source; Big only contributes its wire action.
        values = {attributes_by_location[index][0]: attributes_by_location[index][3]
                  for index in children[location]}
        x, y = int(values['grid_x']), int(values['grid_y'])
        if tool == 0:
            cells[x, y] = location
            width, height = int(values['grid_width']), int(values['grid_height'])
        clicks[item.references[location]] = tool, x, y
    required_refs = set(space.structure.references) - clicks.keys()
    roots = [location for kind in ('context', 'player', 'potion') if kind in item.groups
             for location in item.groups[kind].locations.tolist()]
    roots.extend(i for i, ref in enumerate(item.references) if ref in required_refs and i not in roots)
    coordinates = tuple(sorted(cells, key=lambda cell: (cell[1], cell[0])))
    roots.extend(cells[coordinate] for coordinate in coordinates)
    selected = sorted({index for root in roots for index in (root, *children.get(root, ()))})
    positions = {old: new for new, old in enumerate(selected)}
    owners = list(range(len(selected)))
    for root in roots:
        for child in children.get(root, ()):
            owners[positions[child]] = positions[root]
    targets = tuple(positions[i] for i in roots if item.references[i] in required_refs)
    return CrystalLayout(_select(item, selected), torch.tensor(owners),
                         tuple(positions[cells[coordinate]] for coordinate in coordinates),
                         coordinates, width, height, targets,
                         tuple(item.references[selected[i]] for i in targets),
                         {ref: clicks[ref] for ref in space.options(('choose_option',))})


class CrystalEncoder(nn.Module):
    """Each convolution channel becomes one whole-board Scene token."""
    def __init__(self, dimension: int, scene_dimension: int, channels: int, *,
                 attribute_dimension: int = 32) -> None:
        super().__init__()
        self.channels = channels
        self.attribute_projection = (nn.Identity() if attribute_dimension == dimension else
                                     nn.Linear(attribute_dimension, dimension, bias=False))
        self.position = nn.Linear(2, dimension, bias=False)
        self.spatial = nn.Sequential(nn.Conv2d(dimension, channels, 3, padding=1), nn.SiLU(),
                                     nn.Conv2d(channels, channels, 3, padding=1), nn.SiLU())
        self.channel_projection = nn.Linear(BOARD_SIZE ** 2, scene_dimension, bias=False)
        self.channel_identity = nn.Parameter(torch.randn(channels, scene_dimension)
                                             / scene_dimension ** 0.5)

    def forward(self, layout: CrystalLayout, scene: SceneInputEncoder) -> tuple[Tensor, Tensor]:
        summaries, objects = self.forward_batch([layout], scene)
        return summaries, objects[0]

    def forward_batch(self, layouts: Sequence[CrystalLayout],
                      scene: SceneInputEncoder) -> tuple[Tensor, list[Tensor]]:
        """Batch fields, convolutions and Scene interaction for compatible boards.

        Resource counts are grouped because injected Scene tokens have no
        padding. Empty resource rows must never become visible attention keys.
        """
        if not layouts:
            raise ValueError('crystal encoder requires layouts')
        groups: dict[tuple[int, int, int], list[int]] = {}
        for index, layout in enumerate(layouts):
            groups.setdefault((layout.width, layout.height, len(layout.resource_roots)), []).append(index)
        summary_rows: dict[int, Tensor] = {}
        object_rows: dict[int, Tensor] = {}
        for (width, height, _), indices in groups.items():
            rows = [layouts[index] for index in indices]
            raw_width = max(len(layout.fields.references) for layout in rows)
            batch = batch_arrays([layout.fields for layout in rows], scene.vocabulary,
                                 max_entities=raw_width)
            grouped_values = scene.fields.forward_groups(batch)
            device = scene.block_types.weight.device
            owners = torch.cat([
                torch.cat((layout.owners, torch.arange(len(layout.owners), raw_width)))
                + row * raw_width for row, layout in enumerate(rows)
            ])
            template = next(iter(grouped_values.values()))
            merged = template.new_zeros((len(rows) * raw_width, scene.field_dimension))
            for kind, values in grouped_values.items():
                locations = batch.groups[kind].locations
                targets = owners[locations[:, 0] * raw_width + locations[:, 1]]
                if kind == 'attribute':
                    # Share the compact attachment gate with ordinary scenes;
                    # expand only the sums at actual cell/resource owners.
                    unique, inverse = torch.unique(targets, sorted=True, return_inverse=True)
                    values = scene.attachment_gates.gate(values)
                    pooled = values.new_zeros((len(unique), scene.attribute_dimension)).index_add(
                        0, inverse.to(device), values)
                    values = self.attribute_projection(pooled)
                    targets = unique
                merged = merged.index_add(0, targets.to(device), values.to(merged.dtype))
            merged = merged.reshape(len(rows), raw_width, scene.field_dimension)
            row_ids = torch.arange(len(rows), device=device)[:, None]
            cell_ids = torch.tensor([layout.cells for layout in rows], device=device)
            cells = merged[row_ids, cell_ids]
            coordinates = cells.new_tensor([layout.coordinates for layout in rows])
            coordinates = coordinates / cells.new_tensor([width, height])
            cells = cells + self.position(coordinates)
            grid = cells.transpose(1, 2).reshape(len(rows), cells.shape[-1], height, width)
            channels = self.spatial(grid)
            if width != BOARD_SIZE or height != BOARD_SIZE:
                channels = F.pad(channels, (0, BOARD_SIZE - width, 0, BOARD_SIZE - height))
            channels = self.channel_projection(channels.flatten(2)) + self.channel_identity
            root_ids = torch.tensor([layout.resource_roots for layout in rows],
                                    dtype=torch.long, device=device)
            resources = scene.main_projection(merged[row_ids, root_ids])
            blocks = torch.stack([layout.fields.block_ids[list(layout.resource_roots)]
                                  for layout in rows]).to(device)
            resources = resources + scene.block_types(blocks)
            summaries, tokens = scene.forward_tokens(torch.cat((channels, resources), dim=1))
            for row, index in enumerate(indices):
                positions = {root: self.channels + i
                             for i, root in enumerate(layouts[index].resource_roots)}
                object_rows[index] = tokens[row, [positions[target] for target in layouts[index].targets]]
                summary_rows[index] = summaries[row].flatten()
        return (torch.stack([summary_rows[index] for index in range(len(layouts))]),
                [object_rows[index] for index in range(len(layouts))])


class CrystalHead(nn.Module):
    """One shared integer embedding with distinct tool/x/y roles and legal subsets."""
    def __init__(self, dimension: int) -> None:
        super().__init__()
        self.tools = nn.Embedding(2, dimension)
        self.roles = nn.Embedding(3, dimension)
        self.coordinate = nn.Sequential(nn.Linear(3, dimension), nn.SiLU(),
                                        nn.Linear(dimension, dimension))
        self.condition = nn.Linear(2 * dimension, dimension)
        self.key = nn.Linear(dimension, dimension, bias=False)
        self._inference_distribution: Callable[[Tensor, Tensor, Tensor, int], tuple[Tensor, Tensor]] | None = None
        self._inference_advance: Callable[[Tensor, Tensor], Tensor] | None = None

    def set_inference_compilation(self, enabled: bool) -> None:
        device = self.tools.weight.device
        self._inference_distribution = (compile_inference_function(
            self._distribution_batch, device=device) if enabled else None)
        self._inference_advance = (compile_inference_function(
            self.advance, device=device) if enabled else None)

    def _distribution_batch(self, query: Tensor, values: Tensor, valid: Tensor,
                            stage: int) -> tuple[Tensor, Tensor]:
        if stage == 0:
            embeddings = self.tools(values)
        else:
            numbers = values.to(query.dtype)
            embeddings = self.coordinate(torch.stack((numbers / 10, torch.log1p(numbers),
                                                       (numbers == 0).to(numbers.dtype)), dim=-1))
        embeddings = embeddings + self.roles.weight[stage]
        keys = self.key(embeddings)
        logits = (keys * query.to(keys.dtype)[:, None]).sum(-1) / query.shape[-1] ** 0.5
        return F.log_softmax(logits.float().masked_fill(~valid, -float('inf')), dim=-1), embeddings

    def distribution_batch(self, query: Tensor, values: Tensor, valid: Tensor,
                           stage: int) -> tuple[Tensor, Tensor]:
        function = (self._inference_distribution if not self.training and not torch.is_grad_enabled()
                    else None) or self._distribution_batch
        return function(query, values, valid, stage)

    def advance_batch(self, query: Tensor, value: Tensor) -> Tensor:
        function = (self._inference_advance if not self.training and not torch.is_grad_enabled()
                    else None) or self.advance
        return function(query, value)

    def embeddings(self, values: Sequence[int], stage: int, reference: Tensor) -> Tensor:
        indices = torch.tensor(values, device=reference.device)
        if stage == 0:
            result = self.tools(indices)
        else:
            numbers = indices.to(reference.dtype)
            result = self.coordinate(torch.stack((numbers / 10, torch.log1p(numbers),
                                                   (numbers == 0).to(numbers.dtype)), dim=-1))
        output: Tensor = result + self.roles.weight[stage]
        return output

    def advance(self, query: Tensor, value: Tensor) -> Tensor:
        return query + torch.tanh(self.condition(torch.cat((query, value), dim=-1)))

    def distribution(self, query: Tensor, layout: CrystalLayout,
                     prefix: tuple[int, ...]) -> tuple[tuple[int, ...], Tensor, Tensor]:
        stage = len(prefix)
        options = tuple(sorted({coordinate[stage] for coordinate in layout.clicks.values()
                                if coordinate[:stage] == prefix}))
        capacity = 1 << (len(options) - 1).bit_length()
        embeddings = self.embeddings((*options, *((0,) * (capacity - len(options)))), stage, query)
        keys = self.key(embeddings)
        logits = keys.mv(query.to(keys.dtype)) / query.shape[-1] ** 0.5
        valid = torch.arange(capacity, device=query.device) < len(options)
        probabilities = F.log_softmax(logits.float().masked_fill(~valid, -float('inf')), dim=0)
        return options, probabilities[:len(options)], embeddings[:len(options)]

    def log_prob(self, query: Tensor, layout: CrystalLayout, reference: str) -> Tensor:
        coordinate = layout.clicks[reference]
        total = query.sum() * 0
        for stage in range(3):
            options, probabilities, embeddings = self.distribution(query, layout, coordinate[:stage])
            index = options.index(coordinate[stage])
            total = total + probabilities[index]
            query = self.advance(query, embeddings[index])
        return total

    def selected_statistics(self, query: Tensor, layout: CrystalLayout,
                            reference: str) -> tuple[Tensor, Tensor]:
        selected = self.log_prob(query, layout, reference)
        # Accuracy is a diagnostic: visit bounded conditional rows under no_grad,
        # retaining only each branch maximum rather than a joint candidate table.
        with torch.no_grad():
            tools, tool_probs, tool_embeddings = self.distribution(query, layout, ())
            maxima: dict[tuple[int, int, int], Tensor] = {}
            for ti, tool in enumerate(tools):
                tool_query = self.advance(query, tool_embeddings[ti])
                xs, x_probs, x_embeddings = self.distribution(tool_query, layout, (tool,))
                for xi, x in enumerate(xs):
                    x_query = self.advance(tool_query, x_embeddings[xi])
                    ys, y_probs, _ = self.distribution(x_query, layout, (tool, x))
                    highest = y_probs.max()
                    for coordinate in layout.clicks.values():
                        if coordinate[:2] == (tool, x):
                            yi = ys.index(coordinate[2])
                            if bool(y_probs[yi] == highest):
                                maxima[coordinate] = tool_probs[ti] + x_probs[xi] + y_probs[yi]
                                break
            # Preserve the public legal-reference order for exact ties.
            candidates = [(ref, maxima[coordinate]) for ref, coordinate in layout.clicks.items()
                          if coordinate in maxima]
            best = int(torch.stack([value for _, value in candidates]).argmax())
            correct = torch.tensor(candidates[best][0] == reference, device=query.device)
        return selected, correct

    def materialize_scores(self, query: Tensor, layout: CrystalLayout,
                           references: Sequence[str], *, autocast_enabled: bool,
                           autocast_dtype: torch.dtype) -> Tensor:
        with torch.autocast(query.device.type, enabled=autocast_enabled, dtype=autocast_dtype):
            return self.scores(query, layout, references)

    def scores(self, query: Tensor, layout: CrystalLayout, references: Sequence[str]) -> Tensor:
        return torch.stack([self.log_prob(query, layout, reference) for reference in references])

    def decode(self, query: Tensor, layout: CrystalLayout, *, sample: bool) -> tuple[str, Tensor]:
        prefix: tuple[int, ...] = ()
        total = query.sum() * 0
        for stage in range(3):
            options, probabilities, embeddings = self.distribution(query, layout, prefix)
            index = int(torch.multinomial(probabilities.exp(), 1)) if sample else int(probabilities.argmax())
            prefix += (options[index],)
            total = total + probabilities[index]
            query = self.advance(query, embeddings[index])
        reference = next(ref for ref, coordinate in layout.clicks.items() if coordinate == prefix)
        return reference, total

    def action_components(self, layout: CrystalLayout, reference: str, anchor: Tensor) -> Tensor:
        return torch.stack([self.embeddings((value,), stage, anchor)[0]
                            for stage, value in enumerate(layout.clicks[reference])])

    def action_components_batch(self, layouts: Sequence[CrystalLayout],
                                references: Sequence[str], anchor: Tensor) -> Tensor:
        """Encode chosen tool/x/y components in one batch per embedding type."""
        coordinates = torch.tensor([layout.clicks[reference]
                                    for layout, reference in zip(layouts, references, strict=True)],
                                   device=anchor.device)
        tools = self.tools(coordinates[:, 0]) + self.roles.weight[0]
        numbers = coordinates[:, 1:].to(anchor.dtype)
        values = self.coordinate(torch.stack((numbers / 10, torch.log1p(numbers),
                                              (numbers == 0).to(numbers.dtype)), dim=-1))
        values = values + self.roles.weight[1:]
        return torch.cat((tools[:, None], values), dim=1)
