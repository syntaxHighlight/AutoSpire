"""Complete actions through scene-local discrete Flow and legal projection."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import mlx.core as mx
import numpy as np
from mlx.nn.layers.activations import silu
from mlx.nn.layers.base import Module
from mlx.nn.layers.embedding import Embedding
from mlx.nn.layers.linear import Linear

from game.action_structure import ACTION_SYMBOLS, ActionCursor, ActionStructure
from game.observation import ProtocolError
from policy.mlx_actions import ROLES, ActionSemantics
from policy.mlx_attention import Attention, RMSNorm, TransformerBlock
from policy.mlx_config import MLXPolicyConfig
from policy.mlx_crystal import COORDINATE_ROLES, CrystalActions, coordinate_token, coordinate_value
from policy.mlx_precision import embedding_weight

PAD = '<flow:pad>'
END = '<flow:end>'
UNSELECTED = '<set:unselected>'
SELECTED = '<set:selected>'
SUBMIT = '<set:submit>'
CANCEL = '<set:cancel>'


@dataclass(frozen=True)
class ActionLayout:
    structure: ActionStructure
    roles: tuple[str, ...]
    domains: tuple[tuple[str, ...], ...]
    crystal: CrystalActions | None = None

    @property
    def unordered(self) -> bool:
        return self.structure.candidates is not None and self.structure.selection_order == 'unordered'

    @property
    def candidate_references(self) -> tuple[str, ...]:
        return tuple(ref for ref, _ in self.structure.candidates or ())

    @property
    def projection_method(self) -> str:
        if self.unordered:
            return 'exact_set_cardinality'
        return 'ordered_beam32' if self.structure.candidates is not None else 'enumerated_commands'

    def semantics(self, action: tuple[str, ...]) -> ActionSemantics:
        return ActionSemantics.from_action(action, self.structure)

    @classmethod
    def from_structure(cls, structure: ActionStructure,
                       crystal: CrystalActions | None = None) -> 'ActionLayout':
        if structure.terminal:
            raise ProtocolError('terminal scene has no MLX Flow action')
        if structure.candidates is not None:
            if structure.selection_order == 'unordered':
                mode = (SUBMIT, CANCEL) if structure.minimum > 0 and structure.cancelable else (SUBMIT,)
                return cls(structure, ('selection_mode', *('selected' for _ in structure.candidates)),
                           (mode, *((UNSELECTED, SELECTED) for _ in structure.candidates)))
            # Maximum selections plus mandatory finish; shorter labels supervise
            # every remaining capacity slot as PAD, independently of label length.
            domain = (*(ref for ref, _ in structure.candidates), 'finish', PAD)
            capacity = structure.maximum + 1
            return cls(structure, ('operation', *('selected' for _ in range(capacity))),
                       (('select_cards',), *(domain for _ in range(capacity))))
        roles = ['operation']
        domains = [structure.choices(structure.start())]
        ordinary = [tokens for tokens, _ in structure.commands
                    if not (crystal is not None and tokens[0] == 'choose_option'
                            and len(tokens) > 1 and tokens[1] in crystal.clicks)]
        for position, role in ((1, 'source'), (2, 'target')):
            references = tuple(sorted({tokens[position] for tokens in ordinary
                                       if len(tokens) > position}))
            if references:
                roles.append(role)
                domains.append((*references, PAD))
        if crystal is not None:
            legal = {ref for tokens, _ in structure.commands if tokens[0] == 'choose_option'
                     for ref in tokens[1:] if ref in crystal.clicks}
            for axis, role in enumerate(COORDINATE_ROLES):
                values = sorted({crystal.clicks[ref][axis] for ref in legal})
                if values:
                    roles.append(role)
                    domains.append((*(coordinate_token(role, value) for value in values), PAD))
        return cls(structure, (*roles, 'stop'), (*domains, (END,)), crystal)

    def target(self, action: tuple[str, ...]) -> tuple[int, ...]:
        semantic = self.semantics(action)
        if self.unordered:
            selected = set(semantic.references)
            return (int(semantic.cancelled), *(int(ref in selected) for ref in self.candidate_references))
        if self.structure.candidates is not None:
            path = (*action, *(PAD for _ in range(len(self.roles) - len(action))))
            return tuple(domain.index(token) for domain, token in zip(self.domains, path, strict=True))
        tokens = dict(zip(('operation', 'source', 'target'), action))
        if (self.crystal is not None and action[0] == 'choose_option'
                and len(action) > 1 and action[1] in self.crystal.clicks):
            tokens.pop('source')
            tokens.update((role, coordinate_token(role, value)) for role, value in zip(
                COORDINATE_ROLES, self.crystal.clicks[action[1]], strict=True))
        tokens['stop'] = END
        return tuple(domain.index(tokens.get(role, PAD))
                     for role, domain in zip(self.roles, self.domains, strict=True))

    def project(self, log_scores: mx.array, *, beam_width: int = 32) -> tuple[tuple[str, ...], mx.array]:
        """Score only enumerated legal commands, including each scene-capacity PAD.

        Ordinary commands are already explicit in the grammar; this creates no
        new Cartesian product and never sends internal noisy slots to the game.
        """
        if type(beam_width) is not int or beam_width < 1:
            raise ValueError('Flow projection beam width must be positive')
        rows: list[list[float]] = np.asarray(log_scores, dtype=np.float32).tolist()
        if self.unordered:
            action = self._project_set(rows)
            target = mx.array(self.target(action))
            return action, mx.take_along_axis(log_scores, target[:, None], axis=-1).sum()
        if self.structure.candidates is not None:
            action = self._project_selection(rows, beam_width=beam_width)
            target = mx.array(self.target(action))
            return action, mx.take_along_axis(log_scores, target[:, None], axis=-1).sum()

        def rank(action: tuple[str, ...]) -> tuple[int, ...]:
            cursor = self.structure.start()
            result = []
            for token in action:
                options = self.structure.choices(cursor)
                result.append(self.structure.greedy_ranks(cursor)[options.index(token)])
                cursor = self.structure.advance(cursor, token)
            return tuple(result)

        actions = [action for action, _ in self.structure.commands]
        targets = [self.target(action) for action in actions]
        scores = [sum(rows[slot][index] for slot, index in enumerate(target)) for target in targets]
        best = min(range(len(actions)), key=lambda index: (-scores[index], rank(actions[index])))
        target = mx.array(targets[best])
        return actions[best], mx.take_along_axis(log_scores, target[:, None], axis=-1).sum()

    def _project_set(self, rows: list[list[float]]) -> tuple[str, ...]:
        candidates = self.structure.candidates or ()
        indices = dict(candidates)
        ranked = sorted(range(len(candidates)), key=lambda index: (
            -(rows[index + 1][1] - rows[index + 1][0]), candidates[index][1]))
        base = math.fsum(row[0] for row in rows[1:])
        prefix = [0.]
        for index in ranked:
            prefix.append(prefix[-1] + rows[index + 1][1] - rows[index + 1][0])
        possibilities: list[tuple[float, int, bool]] = []
        for count in range(self.structure.minimum, self.structure.maximum + 1):
            possibilities.append((rows[0][0] + base + prefix[count], count, False))
        if self.structure.minimum > 0 and self.structure.cancelable:
            possibilities.append((rows[0][1] + base, 0, True))
        if not possibilities:
            raise ProtocolError('set Flow grammar has no complete action')
        best_score = max(item[0] for item in possibilities)
        tied = [item for item in possibilities if item[0] == best_score]
        _, count, _ = min(tied, key=lambda item: tuple(sorted(
            indices[candidates[index][0]] for index in ranked[:item[1]])))
        selected = self.structure.canonical_selected(tuple(candidates[index][0] for index in ranked[:count]))
        action = ('select_cards', *selected, 'finish')
        # The same grammar validates projection, labels and engine commits.
        # Only the winning command is assembled: variable maximum cardinality
        # does not enumerate the candidate power set or every ordered prefix.
        self.structure.complete_command(self.structure.cursor(action), revision=self.structure.revision)
        return action

    def _project_selection(self, rows: list[list[float]], *, beam_width: int = 32
                           ) -> tuple[str, ...]:
        """Bound search paths, never legal candidates or the complete command.

        Every active prefix considers every grammar choice. Completed paths
        include all PAD scores, so early finish competes at the same capacity.
        This is a bounded endpoint-score search, not an action likelihood.
        """
        indices = [{token: index for index, token in enumerate(domain)} for domain in self.domains]
        beams: list[tuple[tuple[str, ...], ActionCursor, float, tuple[int, ...]]] = [
            ((), self.structure.start(), 0., ())]
        complete: list[tuple[tuple[str, ...], float, tuple[int, ...]]] = []
        for slot in range(len(self.roles)):
            expanded = []
            for prefix, cursor, partial, rank in beams:
                options = self.structure.choices(cursor)
                ranks = self.structure.greedy_ranks(cursor)
                for token, tie in zip(options, ranks, strict=True):
                    action = (*prefix, token)
                    following = self.structure.advance(cursor, token)
                    score = partial + rows[slot][indices[slot][token]]
                    order = (*rank, tie)
                    if not self.structure.choices(following):
                        score += sum(rows[tail][indices[tail][PAD]]
                                     for tail in range(slot + 1, len(self.roles)))
                        complete.append((action, score, order))
                    else:
                        expanded.append((action, following, score, order))
            expanded.sort(key=lambda item: (-item[2], item[3]))
            beams = expanded[:beam_width]
            if not beams:
                break
        if not complete:
            raise ProtocolError('selection Flow grammar has no complete action')
        return min(complete, key=lambda item: (-item[1], item[2]))[0]


@dataclass(frozen=True)
class FlowNoise:
    categories: mx.array
    time: mx.array
    target: mx.array


def training_noise(layout: ActionLayout, action: tuple[str, ...], key: mx.array) -> FlowNoise:
    source_key, time_key, mixture_key = mx.random.split(key, 3)
    counts = mx.array([len(domain) for domain in layout.domains])
    source = mx.floor(mx.random.uniform(shape=(len(counts),), key=source_key) * counts).astype(mx.int32)
    time = mx.random.uniform(key=time_key)
    target = mx.array(layout.target(action))
    endpoint = mx.random.uniform(shape=target.shape, key=mixture_key) < time
    return FlowNoise(mx.where(endpoint, target, source), time, target)


class FlowHead(Module):
    def __init__(self, config: MLXPolicyConfig) -> None:
        super().__init__()  # type: ignore[no-untyped-call]  # MLX Module lacks annotations.
        width = config.flow_dimension
        self.operations = Embedding(len(ACTION_SYMBOLS), width)
        self.specials = Embedding(2, width)
        self.binary = Embedding(2, width)
        self.selection_modes = Embedding(2, width)
        self.tools = Embedding(2, width)
        self.coordinates = Linear(3, width, bias=False)
        self.objects = Linear(config.dimension, width, bias=False)
        self.context = Linear(config.trace_dimension, width, bias=False)
        self.roles = Embedding(len(ROLES), width)
        self.time_input = Linear(3, width)
        self.time_output = Linear(width, width)
        self.cross = Attention(width, config.flow_heads)
        self.layers = [TransformerBlock(width, config.flow_heads, 8 * width // 3)
                       for _ in range(config.flow_layers)]
        self.norm = RMSNorm(width)
        self.output = Linear(width, width, bias=False)

    def candidates(self, layout: ActionLayout, objects: mx.array,
                   references: tuple[str, ...]) -> tuple[mx.array, mx.array]:
        positions = {ref: index for index, ref in enumerate(references)}
        projected = self.objects(objects)
        capacity = max(map(len, layout.domains))
        if layout.unordered:
            mode = embedding_weight(self.operations)[ACTION_SYMBOLS.index('select_cards')]
            set_rows = [mx.stack([mode + embedding_weight(self.selection_modes)[index]
                              for index in range(len(layout.domains[0]))])]
            if len(layout.domains[0]) < capacity:
                set_rows[0] = mx.pad(set_rows[0], [(0, capacity - len(layout.domains[0])), (0, 0)])
            set_rows.extend(projected[positions[ref]][None] + embedding_weight(self.binary)
                        for ref in layout.candidate_references)
            set_valid = [[True] * len(domain) + [False] * (capacity - len(domain))
                     for domain in layout.domains]
            return mx.stack(set_rows), mx.array(set_valid)
        rows: list[mx.array] = []
        valid: list[list[bool]] = []
        for domain in layout.domains:
            values = []
            for token in domain:
                if token in ACTION_SYMBOLS:
                    values.append(embedding_weight(self.operations)[ACTION_SYMBOLS.index(token)])
                elif token in (PAD, END):
                    values.append(embedding_weight(self.specials)[(PAD, END).index(token)])
                elif token in positions:
                    values.append(projected[positions[token]])
                else:
                    role = layout.roles[len(rows)]
                    coordinate = coordinate_value(token, role) if role in COORDINATE_ROLES else None
                    if coordinate is None:
                        raise ProtocolError('Flow candidate lacks an encoded current entity')
                    if role == 'tool':
                        values.append(embedding_weight(self.tools)[coordinate])
                    else:
                        number = mx.array(float(coordinate))
                        values.append(self.coordinates(mx.stack([number / 10, mx.log1p(number), (number == 0).astype(mx.float32)])))
            values.extend(mx.zeros_like(embedding_weight(self.specials)[0])
                          for _ in range(capacity - len(domain)))
            rows.append(mx.stack(values))
            valid.append([True] * len(domain) + [False] * (capacity - len(domain)))
        return mx.stack(rows), mx.array(valid)

    def __call__(self, state: mx.array, objects: mx.array, references: tuple[str, ...],
                 layout: ActionLayout, noisy: mx.array, time: mx.array) -> mx.array:
        return self.forward_batch([state], [objects], [references], [layout], [noisy], [time])[0]

    def forward_batch(self, states: Sequence[mx.array], objects: Sequence[mx.array],
                      references: Sequence[tuple[str, ...]], layouts: Sequence[ActionLayout],
                      noisy: Sequence[mx.array], times: Sequence[mx.array], *, padding: int = 0
                      ) -> mx.array:
        """One masked SDPA batch; candidate padding is never an action category."""
        if not layouts or not (len(states) == len(objects) == len(references)
                               == len(layouts) == len(noisy) == len(times)):
            raise ValueError('Flow forward requires a nonempty matching batch')
        if type(padding) is not int or padding < 0:
            raise ValueError('Flow padding must be nonnegative')
        slots = max(len(layout.roles) for layout in layouts) + padding
        categories = max(max(map(len, layout.domains)) for layout in layouts)
        keys_length = max(len(row) for row in objects) + 1 + padding
        width = self.roles.weight.shape[-1]
        candidate_rows = []
        category_masks = []
        inputs = []
        key_rows = []
        key_masks = []
        slot_masks = []
        positions = mx.arange(slots)[:, None]
        frequencies = mx.exp(-math.log(10000.) * mx.arange(0, width, 2) / width)
        angles = positions * frequencies[None]
        order = mx.stack([mx.sin(angles), mx.cos(angles)], axis=-1).reshape(slots, -1)[:, :width]
        for state, entities, refs, layout, current, time in zip(
                states, objects, references, layouts, noisy, times, strict=True):
            candidates, valid = self.candidates(layout, entities, refs)
            length, capacity = candidates.shape[:2]
            if current.shape != (length,):
                raise ProtocolError('Flow noise does not match its complete action layout')
            selected = mx.take_along_axis(candidates, current[:, None, None], axis=1).squeeze(1)
            role_ids = mx.array([ROLES.index(role) for role in layout.roles])
            time_input = mx.stack([time, mx.sin(math.pi * time), mx.cos(math.pi * time)])
            context = self.context(state)
            values = (selected + self.roles(role_ids)
                      + (0 if layout.unordered else order[:length].astype(selected.dtype))
                      + self.time_output(silu(self.time_input(time_input))) + context)
            inputs.append(mx.pad(values, [(0, slots - length), (0, 0)]))
            candidate_rows.append(mx.pad(candidates, [(0, slots - length),
                                                     (0, categories - capacity), (0, 0)]))
            category_masks.append(mx.pad(valid, [(0, slots - length), (0, categories - capacity)]))
            keys = mx.concatenate([context[None], self.objects(entities)], axis=0)
            key_rows.append(mx.pad(keys, [(0, keys_length - len(keys)), (0, 0)]))
            key_masks.append(mx.arange(keys_length) < len(keys))
            slot_masks.append(mx.arange(slots) < length)
        values = mx.stack(inputs)
        slot_valid = mx.stack(slot_masks)
        values = values + self.cross(values, mx.stack(key_rows), key_valid=mx.stack(key_masks),
                                     query_valid=slot_valid)
        for layer in self.layers:
            values = layer(values, valid=slot_valid)
        logits = mx.sum(self.output(self.norm(values))[:, :, None, :]
                        * mx.stack(candidate_rows), axis=-1) / width ** .5
        return mx.where(mx.stack(category_masks), logits.astype(mx.float32), -float('inf'))


def endpoint_loss(logits: mx.array, target: mx.array, layout: ActionLayout | None = None) -> mx.array:
    losses = (mx.logsumexp(logits, axis=-1)
              - mx.take_along_axis(logits, target[:, None], axis=-1).squeeze(-1))
    if layout is not None and layout.unordered:
        # A forced submit mode carries no supervision. Cancellation, when the
        # public protocol distinguishes it from a legal empty submit, is a
        # separate state. Candidate denominator never depends on label count.
        mode_count = int(len(layout.domains[0]) > 1)
        denominator = len(layout.candidate_references) + mode_count
        return losses[1 - mode_count:].sum() / max(1, denominator)
    return losses.mean()
