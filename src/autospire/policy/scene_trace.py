"""Action-supervised scene summaries and causal full-history policy."""

import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from autospire.encoding.scene_encoder import SceneInputEncoder, SceneVectors
from autospire.encoding.scene_input import SceneInputAdapter
from autospire.encoding.tensors import Vocabulary
from autospire.game.actions import ActionSpace
from autospire.game.observation import Observation, ProtocolError
from autospire.policy.model import SYMBOLS, ActionScores, schema_fingerprint


@dataclass(frozen=True)
class SceneTraceConfig:
    vocabulary: Vocabulary
    dimension: int = 64
    heads: int = 4
    scene_layers: int = 1
    trace_layers: int = 2
    summary_tokens: int = 4
    max_entities: int = 4096
    max_action_tokens: int = 512
    max_trace_tokens: int = 32768
    scene_loops: int = 1
    trace_loops: int = 1

    def __post_init__(self) -> None:
        if any(type(v) is not int or v < 1 for k, v in asdict(self).items() if k != 'vocabulary'):
            raise ProtocolError('positive integer Scene/Trace configuration required')
        if self.dimension % self.heads:
            raise ProtocolError('dimension must be divisible by heads')

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TraceStep:
    observation: Observation
    space: ActionSpace
    action: tuple[str, ...] | None = None


@dataclass(frozen=True)
class TraceMemory:
    trajectories: tuple[tuple[TraceStep, ...], ...]
    scenes: SceneVectors
    summaries: Tensor
    scene_indices: tuple[tuple[int, ...], ...]
    objects: tuple[Tensor, ...]
    keys: tuple[Tensor, ...]
    references: tuple[tuple[str, ...], ...]

    def prefix(self, trajectory: int, steps: int) -> 'TraceMemory':
        return replace(self, trajectories=(self.trajectories[trajectory][:steps],),
                       scene_indices=(self.scene_indices[trajectory][:steps],))


@dataclass(frozen=True)
class _Query:
    batch: int
    position: int
    scene: int
    options: tuple[str, ...]
    choice: tuple[int, int, int]


@dataclass(frozen=True)
class TraceSupervision:
    scores: ActionScores
    targets: Tensor
    # Each scored choice is identified without exposing internal sequence positions.
    choices: tuple[tuple[int, int, int], ...]  # trajectory, scene, action sub-selection
    loss_sum: Tensor
    action_count: int

    @property
    def loss(self) -> Tensor:
        return self.loss_sum / max(1, self.action_count)


class SceneTracePolicy(nn.Module):
    """Public encode/score/loss/act boundary with explicit completed history."""

    def __init__(self, config: SceneTraceConfig) -> None:
        super().__init__()
        self.policy_config = config
        self.vocabulary = config.vocabulary
        d = config.dimension
        self.scene = SceneInputEncoder(self.vocabulary, dimension=d, heads=config.heads,
                                       layers=config.scene_layers, max_entities=config.max_entities,
                                       loops=config.scene_loops)
        self.summary_queries = nn.Parameter(torch.randn(config.summary_tokens, d) / math.sqrt(d))
        self.summarize = nn.MultiheadAttention(d, config.heads, dropout=0, batch_first=True)
        self.trace = nn.TransformerEncoder(nn.TransformerEncoderLayer(
            d, config.heads, 4 * d, dropout=0, batch_first=True,
        ), config.trace_layers, enable_nested_tensor=False)
        self.symbols = nn.Embedding(len(SYMBOLS), d)
        self.roles = nn.Embedding(config.max_action_tokens, d)
        self.positions = nn.Embedding(config.max_trace_tokens, d)
        self.pointer_query = nn.Linear(d, d, bias=False)
        self.pointer_key = nn.Linear(d, d, bias=False)
        self.symbol_head = nn.Linear(d, len(SYMBOLS))

    @property
    def device(self) -> torch.device:
        return self.summary_queries.device

    def encode(self, trajectories: Sequence[Sequence[TraceStep]]) -> TraceMemory:
        if not trajectories or any(not steps for steps in trajectories):
            raise ProtocolError('empty trajectory batch')
        indices = []
        flat: list[TraceStep] = []
        for steps in trajectories:
            if any(s.space.terminal for s in steps[:-1]):
                raise ProtocolError('terminal observation must end a trajectory')
            if any(s.action is None for s in steps[:-1]):
                raise ProtocolError('history requires completed actions')
            indices.append(tuple(range(len(flat), len(flat) + len(steps))))
            flat.extend(steps)
        scenes = self.scene([SceneInputAdapter().encode(s.observation) for s in flat])
        keys = torch.cat((scenes.records, scenes.block_headers, scenes.maps), dim=1)
        valid = torch.cat((scenes.mask, torch.ones(scenes.block_headers.shape[:2],
                           dtype=torch.bool, device=self.device), scenes.map_mask), dim=1)
        summaries, _ = self.summarize(self.summary_queries[None].expand(len(flat), -1, -1),
                                      keys, keys, key_padding_mask=~valid, need_weights=False)
        references = tuple(scenes.references[i] + scenes.map_references[i]
                           + scenes.attachment_references[i] for i in range(len(flat)))
        objects = tuple(torch.cat((scenes.records[i, :len(scenes.references[i])],
                                   scenes.maps[i, :len(scenes.map_references[i])],
                                   scenes.attachments[i, :len(scenes.attachment_references[i])]))
                        for i in range(len(flat)))
        return TraceMemory(tuple(tuple(t) for t in trajectories), scenes, summaries, tuple(indices),
                           objects, tuple(self.pointer_key(value) for value in objects), references)

    def _action_input(self, memory: TraceMemory, scene: int, token: str, role: int) -> Tensor:
        if role >= self.policy_config.max_action_tokens:
            raise ProtocolError('action resource limit exceeded')
        objects, refs = memory.objects[scene], memory.references[scene]
        if token in SYMBOLS:
            value = self.symbols.weight[SYMBOLS.index(token)]
        elif token in refs:
            value = objects[refs.index(token)]
        else:
            raise ProtocolError('unknown action reference')
        return value + self.roles.weight[role]

    def _sequence(self, memory: TraceMemory, prefixes: Sequence[tuple[str, ...]] | None
                  ) -> tuple[Tensor, list[_Query]]:
        rows = []
        queries = []
        for b, steps in enumerate(memory.trajectories):
            pieces: list[Tensor] = []
            length = 0
            map_version = None
            for t, step in enumerate(steps):
                scene = memory.scene_indices[b][t]
                version = _map_version(step.observation)
                if version is not None and version != map_version:
                    count = len(memory.scenes.map_references[scene])
                    pieces.append(memory.scenes.maps[scene, :count])
                    length += count
                    map_version = version
                vectors = memory.summaries[scene]
                pieces.append(vectors)
                length += len(vectors)
                last = t == len(steps) - 1
                action = prefixes[b] if prefixes is not None and last else step.action
                if step.space.terminal and prefixes is None:
                    if action not in (None, ()):
                        raise ProtocolError('terminal state has no action')
                    continue
                if action is None:
                    raise ProtocolError('supervision requires an action')
                if prefixes is None or not last:
                    step.space.command(action, revision=step.space.revision)
                for j, token in enumerate(action):
                    options = step.space.options(action[:j])
                    if token not in options:
                        raise ProtocolError('label violates legal action mask')
                    if prefixes is None:
                        queries.append(_Query(b, length - 1, scene, options, (b, t, j)))
                    pieces.append(self._action_input(memory, scene, token, j)[None])
                    length += 1
                if prefixes is not None and last:
                    options = step.space.options(action)
                    if not options:
                        raise ProtocolError('cannot score a completed action')
                    queries.append(_Query(b, length - 1, scene, options, (b, t, len(action))))
            if length > self.policy_config.max_trace_tokens:
                raise ProtocolError('trace resource limit exceeded; history was not truncated')
            rows.append(torch.cat(pieces))
        inputs = nn.utils.rnn.pad_sequence(rows, batch_first=True)
        length = inputs.shape[1]
        inputs = inputs + self.positions(torch.arange(length, device=self.device))[None]
        padding = torch.arange(length, device=self.device)[None] >= torch.tensor(
            [len(row) for row in rows], device=self.device)[:, None]
        causal = torch.ones(length, length, dtype=torch.bool, device=self.device).triu(1)
        hidden = inputs
        # Positions are added once; each shared pass remains causal and keeps
        # its gradients. No KV state is retained between calls or loop depths.
        for _ in range(self.policy_config.trace_loops):
            hidden = self.trace(hidden, mask=causal, src_key_padding_mask=padding)
            hidden = hidden.masked_fill(padding[..., None], 0)
        return hidden, queries

    def _scores(self, memory: TraceMemory, hidden: Tensor,
                queries: list[_Query]
                ) -> ActionScores:
        rows = []
        for request in queries:
            query = hidden[request.batch, request.position]
            scene, options = request.scene, request.options
            refs = memory.references[scene]
            values = torch.cat((self.symbol_head(query),
                                memory.keys[scene] @ self.pointer_query(query)
                                / math.sqrt(self.policy_config.dimension)))
            indices = []
            for token in options:
                if token in SYMBOLS:
                    indices.append(SYMBOLS.index(token))
                elif token in refs:
                    indices.append(len(SYMBOLS) + refs.index(token))
                else:
                    raise ProtocolError('legal option lacks an encoded entity')
            rows.append(values[indices])
        if not rows:
            return ActionScores(hidden.new_empty((0, 0)), ())
        return ActionScores(nn.utils.rnn.pad_sequence(rows, batch_first=True, padding_value=-math.inf),
                            tuple(q.options for q in queries))

    def score(self, memory: TraceMemory, prefixes: Sequence[tuple[str, ...]],
              spaces: Sequence[ActionSpace]) -> ActionScores:
        if len(prefixes) != len(memory.trajectories) or len(spaces) != len(prefixes):
            raise ProtocolError('action batch size mismatch')
        if any(s != t[-1].space for s, t in zip(spaces, memory.trajectories, strict=True)):
            raise ProtocolError('action space does not match current observation')
        hidden, queries = self._sequence(memory, prefixes)
        return self._scores(memory, hidden, queries)

    def supervise(self, memory: TraceMemory) -> TraceSupervision:
        hidden, queries = self._sequence(memory, None)
        scores = self._scores(memory, hidden, queries)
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
        total = F.cross_entropy(scores.logits, labels, reduction='sum') if targets else hidden.sum()*0
        return TraceSupervision(scores, labels, tuple(q.choice for q in queries), total, len(active_actions))

    def loss(self, memory: TraceMemory) -> Tensor:
        return self.supervise(memory).loss

    @torch.no_grad()
    def act(self, memory: TraceMemory, spaces: Sequence[ActionSpace]) -> list[tuple[str, ...]]:
        if len(spaces) != len(memory.trajectories):
            raise ProtocolError('inference batch size mismatch')
        # Keep each trajectory isolated while variable-length actions finish.
        result = []
        for b, space in enumerate(spaces):
            view = memory.prefix(b, len(memory.trajectories[b]))
            prefix: tuple[str, ...] = ()
            for _ in range(self.policy_config.max_action_tokens):
                if not space.options(prefix):
                    result.append(prefix)
                    break
                scores = self.score(view, [prefix], [space])
                prefix += (scores.tokens[0][int(scores.logits[0].argmax())],)
            else:
                if space.options(prefix):
                    raise ProtocolError('action decoding resource limit exceeded')
                result.append(prefix)
        return result

    def save_pretrained(self, directory: str | Path) -> None:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        config = self.policy_config.to_dict()
        config.update(architecture='scene-trace-v2', tensor_schema=schema_fingerprint())
        (path / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
        torch.save(self.state_dict(), path / 'model.pt')

    @classmethod
    def from_pretrained(cls, directory: str | Path) -> 'SceneTracePolicy':
        path = Path(directory)
        raw: dict[str, Any] = json.loads((path / 'config.json').read_text())
        if raw.pop('architecture', None) != 'scene-trace-v2' or (
            raw.pop('tensor_schema', None) != schema_fingerprint()
        ):
            raise ProtocolError('incompatible Scene/Trace checkpoint')
        if set(raw) != {field.name for field in fields(SceneTraceConfig)}:
            raise ProtocolError('incompatible Scene/Trace configuration fields')
        vocab = raw.pop('vocabulary')
        raw['vocabulary'] = Vocabulary(
            {k: tuple(v) for k, v in vocab['categories'].items()}, tuple(vocab['relations']),
            vocab['protocol'], vocab['game_build'], vocab.get('catalog_fingerprint'))
        model = cls(SceneTraceConfig(**raw))
        model.load_state_dict(torch.load(path / 'model.pt', weights_only=True, map_location='cpu'))
        return model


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
