"""Public crystal board preparation and conditional integer-coordinate decisions."""
from collections.abc import Sequence
from dataclasses import dataclass, replace
from decimal import Decimal

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from encoding.arrays import ArrayDecimal, ArrayGroup, ArrayNumber, ArraySceneInput, batch_arrays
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
    def __init__(self, dimension: int, scene_dimension: int, channels: int) -> None:
        super().__init__()
        self.channels = channels
        self.position = nn.Linear(2, dimension, bias=False)
        self.spatial = nn.Sequential(nn.Conv2d(dimension, channels, 3, padding=1), nn.SiLU(),
                                     nn.Conv2d(channels, channels, 3, padding=1), nn.SiLU())
        self.channel_projection = nn.Linear(BOARD_SIZE ** 2, scene_dimension, bias=False)
        self.channel_identity = nn.Parameter(torch.randn(channels, scene_dimension)
                                             / scene_dimension ** 0.5)

    def forward(self, layout: CrystalLayout, scene: SceneInputEncoder) -> tuple[Tensor, Tensor]:
        batch = batch_arrays([layout.fields], scene.vocabulary,
                             max_entities=len(layout.fields.references))
        values = scene.fields(batch)[0]
        owners = layout.owners.to(values.device)
        merged = torch.zeros_like(values).index_add(0, owners, values)
        cells = merged[list(layout.cells)]
        coordinates = cells.new_tensor(layout.coordinates)
        coordinates = coordinates / cells.new_tensor([layout.width, layout.height])
        cells = cells + self.position(coordinates)
        grid = cells.T.reshape(1, cells.shape[-1], layout.height, layout.width)
        channels = self.spatial(grid)
        # The native minigame is 11x11. Tiny fixture boards retain their origin
        # and are zero-filled before the shared, position-sensitive flatten map.
        if layout.width != BOARD_SIZE or layout.height != BOARD_SIZE:
            channels = F.pad(channels, (0, BOARD_SIZE - layout.width, 0, BOARD_SIZE - layout.height))
        channels = self.channel_projection(channels.flatten(2)) + self.channel_identity
        roots = layout.resource_roots
        resources = scene.main_projection(merged[list(roots)])
        blocks = layout.fields.block_ids[list(roots)].to(values.device)
        resources = resources + scene.block_types(blocks)
        summaries, tokens = scene.forward_tokens(torch.cat((channels, resources[None]), dim=1))
        resource_positions = {root: self.channels + i for i, root in enumerate(roots)}
        objects = tokens[0, [resource_positions[target] for target in layout.targets]]
        return summaries.flatten(1), objects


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
        return query + torch.tanh(self.condition(torch.cat((query, value))))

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
