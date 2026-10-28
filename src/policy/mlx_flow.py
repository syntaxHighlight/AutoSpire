"""Ordinary complete actions through scene-local discrete Flow and legal projection."""

import math
from dataclasses import dataclass

import mlx.core as mx
from mlx.nn.layers.activations import silu
from mlx.nn.layers.base import Module
from mlx.nn.layers.embedding import Embedding
from mlx.nn.layers.linear import Linear

from game.action_structure import ACTION_SYMBOLS, ActionStructure
from game.observation import ProtocolError
from policy.mlx_attention import Attention, RMSNorm, TransformerBlock
from policy.mlx_config import MLXPolicyConfig

PAD = '<flow:pad>'
END = '<flow:end>'
ROLES = ('operation', 'source', 'target', 'stop')


@dataclass(frozen=True)
class ActionLayout:
    structure: ActionStructure
    roles: tuple[str, ...]
    domains: tuple[tuple[str, ...], ...]

    @classmethod
    def from_structure(cls, structure: ActionStructure) -> 'ActionLayout':
        if structure.terminal or structure.candidates is not None:
            raise ProtocolError('ordinary MLX Flow requires a nonterminal ordinary decision')
        roles = ['operation']
        domains = [structure.choices(structure.start())]
        for position, role in ((1, 'source'), (2, 'target')):
            references = tuple(sorted({tokens[position] for tokens, _ in structure.commands
                                       if len(tokens) > position}))
            if references:
                roles.append(role)
                domains.append((*references, PAD))
        return cls(structure, (*roles, 'stop'), (*domains, (END,)))

    def target(self, action: tuple[str, ...]) -> tuple[int, ...]:
        self.structure.complete_command(self.structure.cursor(action), revision=self.structure.revision)
        tokens = dict(zip(('operation', 'source', 'target'), action))
        tokens['stop'] = END
        return tuple(domain.index(tokens.get(role, PAD))
                     for role, domain in zip(self.roles, self.domains, strict=True))

    def project(self, log_scores: mx.array) -> tuple[tuple[str, ...], mx.array]:
        """Score only enumerated legal commands, including each scene-capacity PAD.

        Ordinary commands are already explicit in the grammar; this creates no
        new Cartesian product and never sends internal noisy slots to the game.
        """
        rows = [[float(log_scores[slot, category]) for category in range(log_scores.shape[1])]
                for slot in range(log_scores.shape[0])]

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
        rows = []
        valid = []
        for domain in layout.domains:
            values = []
            for token in domain:
                if token in ACTION_SYMBOLS:
                    values.append(self.operations.weight[ACTION_SYMBOLS.index(token)])
                elif token in (PAD, END):
                    values.append(self.specials.weight[(PAD, END).index(token)])
                elif token in positions:
                    values.append(projected[positions[token]])
                else:
                    raise ProtocolError('Flow candidate lacks an encoded current entity')
            values.extend(mx.zeros_like(self.specials.weight[0]) for _ in range(capacity - len(domain)))
            rows.append(mx.stack(values))
            valid.append([True] * len(domain) + [False] * (capacity - len(domain)))
        return mx.stack(rows), mx.array(valid)

    def __call__(self, state: mx.array, objects: mx.array, references: tuple[str, ...],
                 layout: ActionLayout, noisy: mx.array, time: mx.array) -> mx.array:
        candidates, valid = self.candidates(layout, objects, references)
        width = candidates.shape[-1]
        selected = mx.take_along_axis(candidates, noisy[:, None, None], axis=1).squeeze(1)
        role_ids = mx.array([ROLES.index(role) for role in layout.roles])
        time_input = mx.stack([time, mx.sin(math.pi * time), mx.cos(math.pi * time)])
        positions = mx.arange(len(layout.roles))[:, None]
        frequencies = mx.exp(-math.log(10000.) * mx.arange(0, width, 2) / width)
        angles = positions * frequencies[None]
        order = mx.stack([mx.sin(angles), mx.cos(angles)], axis=-1).reshape(len(layout.roles), -1)[:, :width]
        context = self.context(state)
        values = (selected + self.roles(role_ids) + order + self.time_output(silu(self.time_input(time_input))) + context)[None]
        keys = mx.concatenate([context[None], self.objects(objects)], axis=0)[None]
        values = values + self.cross(values, keys)
        for layer in self.layers:
            values = layer(values)
        logits = mx.sum(self.output(self.norm(values))[0, :, None, :] * candidates, axis=-1) / width ** .5
        return mx.where(valid, logits.astype(mx.float32), -float('inf'))


def endpoint_loss(logits: mx.array, target: mx.array) -> mx.array:
    return (mx.logsumexp(logits, axis=-1)
            - mx.take_along_axis(logits, target[:, None], axis=-1).squeeze(-1)).mean()
