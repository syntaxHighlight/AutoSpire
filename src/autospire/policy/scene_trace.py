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

from autospire.encoding.scene_encoder import SceneInputEncoder
from autospire.encoding.scene_input import SceneInput, SceneInputAdapter
from autospire.encoding.tensors import Vocabulary
from autospire.game.actions import ActionSpace
from autospire.game.observation import Observation, ProtocolError
from autospire.policy.contracts import SYMBOLS, ActionScores, schema_fingerprint
from autospire.policy.trace_backbone import TraceBackbone, TraceCache, trace_backbone_config

# These are batching budgets, not limits on an individual legal scene. A scene
# that exceeds either budget is encoded alone under the existing entity limit.
_SCENE_BATCH_SIZE = 32
_SCENE_BATCH_ENTITY_SLOTS = 8192
_SCENE_BATCH_ATTENTION_CELLS = 262144


def _scene_batches(scenes: Sequence[SceneInput]) -> tuple[tuple[int, ...], ...]:
    """Group similar field/attention sizes without changing scene identity."""
    groups: dict[tuple[int, int], list[int]] = {}
    for i, scene in enumerate(scenes):
        entities = 1 << (len(scene.all_entities) - 1).bit_length()
        records = 1 << (len(scene.records) - 1).bit_length()
        groups.setdefault((entities, records), []).append(i)
    batches: list[tuple[int, ...]] = []
    for (entities, records), indices in sorted(groups.items()):
        size = max(1, min(_SCENE_BATCH_SIZE, _SCENE_BATCH_ENTITY_SLOTS // entities,
                          _SCENE_BATCH_ATTENTION_CELLS // (records * records)))
        batches.extend(tuple(indices[start:start + size])
                       for start in range(0, len(indices), size))
    return tuple(batches)


@dataclass(frozen=True)
class _EncodedScene:
    summary: Tensor
    maps: Tensor
    objects: Tensor
    keys: Tensor
    references: tuple[str, ...]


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
        if (self.dimension // self.heads) % 2:
            raise ProtocolError('Trace attention head dimension must be even for RoPE')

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
    maps: tuple[Tensor, ...]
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
        self.trace = TraceBackbone(dimension=d, heads=config.heads, layers=config.trace_layers,
                                   loops=config.trace_loops, max_tokens=config.max_trace_tokens)
        self.symbols = nn.Embedding(len(SYMBOLS), d)
        self.roles = nn.Embedding(config.max_action_tokens, d)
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
        inputs = [SceneInputAdapter().encode(s.observation) for s in flat]
        encoded: dict[int, _EncodedScene] = {}
        for batch in _scene_batches(inputs):
            values = self._encode_scene_batch([inputs[i] for i in batch])
            encoded.update(zip(batch, values, strict=True))
        ordered = [encoded[i] for i in range(len(flat))]
        return TraceMemory(tuple(tuple(t) for t in trajectories),
                           tuple(s.maps for s in ordered),
                           torch.stack([s.summary for s in ordered]), tuple(indices),
                           tuple(s.objects for s in ordered), tuple(s.keys for s in ordered),
                           tuple(s.references for s in ordered))

    def _encode_scene_batch(self, inputs: Sequence[SceneInput]) -> tuple[_EncodedScene, ...]:
        scenes = self.scene(inputs)
        keys = torch.cat((scenes.records, scenes.block_headers, scenes.maps), dim=1)
        valid = torch.cat((scenes.mask, torch.ones(scenes.block_headers.shape[:2],
                           dtype=torch.bool, device=self.device), scenes.map_mask), dim=1)
        summaries, _ = self.summarize(self.summary_queries[None].expand(len(inputs), -1, -1),
                                      keys, keys, key_padding_mask=~valid, need_weights=False)
        result = []
        # Unbind once per bucket so scene lookups do not each scatter a gradient
        # over a whole padded batch. Only unpadded maps/objects escape this method.
        for i, (summary, records, maps, attachments) in enumerate(zip(
            summaries.unbind(0), scenes.records.unbind(0), scenes.maps.unbind(0),
            scenes.attachments.unbind(0), strict=True,
        )):
            refs = scenes.references[i]
            map_refs = scenes.map_references[i]
            attached_refs = scenes.attachment_references[i]
            maps = maps[:len(map_refs)]
            objects = torch.cat((records[:len(refs)], maps, attachments[:len(attached_refs)]))
            result.append(_EncodedScene(summary, maps, objects, self.pointer_key(objects),
                                        refs + map_refs + attached_refs))
        return tuple(result)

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

    def _scene_inputs(self, memory: TraceMemory, scene: int, step: TraceStep,
                      map_version: str | None) -> tuple[Tensor, str | None]:
        version = _map_version(step.observation)
        if version is not None and version != map_version:
            return torch.cat((memory.maps[scene], memory.summaries[scene])), version
        return memory.summaries[scene], map_version

    def _action_inputs(self, memory: TraceMemory, scene: int, step: TraceStep,
                       action: tuple[str, ...], *, complete: bool) -> Tensor:
        if complete:
            step.space.command(action, revision=step.space.revision)
        vectors = []
        for j, token in enumerate(action):
            if token not in step.space.options(action[:j]):
                raise ProtocolError('label violates legal action mask')
            vectors.append(self._action_input(memory, scene, token, j))
        return torch.stack(vectors) if vectors else memory.summaries.new_empty(
            (0, self.policy_config.dimension))

    def _check_trace_length(self, length: int) -> None:
        if length > self.policy_config.max_trace_tokens:
            raise ProtocolError('trace resource limit exceeded; history was not truncated')

    def _sequence_row(self, memory: TraceMemory, batch: int, prefix: tuple[str, ...] | None
                      ) -> tuple[Tensor, list[_Query]]:
        pieces: list[Tensor] = []
        queries: list[_Query] = []
        steps = memory.trajectories[batch]
        length = 0
        map_version = None
        for t, step in enumerate(steps):
            scene = memory.scene_indices[batch][t]
            vectors, map_version = self._scene_inputs(memory, scene, step, map_version)
            pieces.append(vectors)
            length += len(vectors)
            last = t == len(steps) - 1
            action = prefix if prefix is not None and last else step.action
            if step.space.terminal:
                if step.action not in (None, ()):
                    raise ProtocolError('terminal state has no action')
                if prefix is not None and last:
                    raise ProtocolError('cannot score a completed action')
                continue
            if action is None:
                raise ProtocolError('supervision requires an action')
            vectors = self._action_inputs(memory, scene, step, action,
                                          complete=prefix is None or not last)
            if prefix is None:
                queries.extend(_Query(batch, length + j - 1, scene,
                                      step.space.options(action[:j]), (batch, t, j))
                               for j in range(len(action)))
            pieces.append(vectors)
            length += len(vectors)
            if prefix is not None and last:
                options = step.space.options(action)
                if not options:
                    raise ProtocolError('cannot score a completed action')
                queries.append(_Query(batch, length - 1, scene, options,
                                      (batch, t, len(action))))
        self._check_trace_length(length)
        return torch.cat(pieces), queries

    def _sequence(self, memory: TraceMemory, prefixes: Sequence[tuple[str, ...]] | None
                  ) -> tuple[Tensor, list[_Query]]:
        rows = []
        queries = []
        for b in range(len(memory.trajectories)):
            row, requests = self._sequence_row(memory, b, None if prefixes is None else prefixes[b])
            rows.append(row)
            queries.extend(requests)
        inputs = nn.utils.rnn.pad_sequence(rows, batch_first=True)
        length = inputs.shape[1]
        padding = torch.arange(length, device=self.device)[None] >= torch.tensor(
            [len(row) for row in rows], device=self.device)[:, None]
        return self.trace(inputs, padding), queries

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
    def act(self, memory: TraceMemory, spaces: Sequence[ActionSpace], *,
            use_cache: bool = True) -> list[tuple[str, ...]]:
        if len(spaces) != len(memory.trajectories):
            raise ProtocolError('inference batch size mismatch')
        if any(s != t[-1].space for s, t in zip(spaces, memory.trajectories, strict=True)):
            raise ProtocolError('action space does not match current observation')
        # Keep each trajectory isolated while variable-length actions finish.
        result: list[tuple[str, ...]] = []
        for b, space in enumerate(spaces):
            if space.terminal:
                result.append(())
                continue
            view = memory.prefix(b, len(memory.trajectories[b]))
            inputs, _ = self._sequence_row(view, 0, ())
            cache = self.trace.new_cache() if use_cache and not self.training else None
            hidden = self.trace.incremental(inputs[None], cache) if cache is not None else None
            result.append(self._decode_action(view, len(inputs), cache, hidden))
        return result

    def _decode_action(self, memory: TraceMemory, context_length: int,
                       cache: TraceCache | None, hidden: Tensor | None) -> tuple[str, ...]:
        step = memory.trajectories[0][-1]
        scene = memory.scene_indices[0][-1]
        prefix: tuple[str, ...] = ()
        for role in range(self.policy_config.max_action_tokens):
            options = step.space.options(prefix)
            if not options:
                return prefix
            if cache is None:
                scores = self.score(memory, [prefix], [step.space])
            else:
                assert hidden is not None
                request = _Query(0, hidden.shape[1] - 1, scene, options,
                                 (0, len(memory.trajectories[0]) - 1, role))
                scores = self._scores(memory, hidden, [request])
            token = scores.tokens[0][int(scores.logits[0].argmax())]
            vector = self._action_input(memory, scene, token, role)
            # Include the final token, even when grammar ends without another score.
            self._check_trace_length(context_length + len(prefix) + 1)
            prefix += (token,)
            if cache is not None:
                hidden = self.trace.incremental(vector[None, None], cache)
        if step.space.options(prefix):
            raise ProtocolError('action decoding resource limit exceeded')
        return prefix

    @torch.no_grad()
    def act_trajectory(self, memory: TraceMemory, trajectory: int = 0, *,
                       use_cache: bool = True) -> list[tuple[str, ...]]:
        """Decode each decision against completed demonstration history.

        All KV state belongs to this call. Predicted actions are discarded before
        appending teacher actions so a wrong prediction cannot alter later inputs.
        """
        if type(trajectory) is not int or not 0 <= trajectory < len(memory.trajectories):
            raise ProtocolError('invalid trajectory index')
        steps = memory.trajectories[trajectory]
        result: list[tuple[str, ...]] = []
        if not use_cache or self.training:
            for t, step in enumerate(steps):
                view = memory.prefix(trajectory, t + 1)
                inputs, _ = self._sequence_row(view, 0, None if step.space.terminal else ())
                if step.space.terminal:
                    result.append(())
                    continue
                result.append(self._decode_action(view, len(inputs), None, None))
                if step.action is not None:
                    teacher = self._action_inputs(memory, memory.scene_indices[trajectory][t],
                                                  step, step.action, complete=True)
                    self._check_trace_length(len(inputs) + len(teacher))
            return result
        cache = self.trace.new_cache()
        map_version = None
        for t, step in enumerate(steps):
            scene = memory.scene_indices[trajectory][t]
            inputs, map_version = self._scene_inputs(memory, scene, step, map_version)
            self._check_trace_length(cache.length + len(inputs))
            hidden = self.trace.incremental(inputs[None], cache)
            if step.space.terminal:
                if step.action not in (None, ()):
                    raise ProtocolError('terminal state has no action')
                result.append(())
                continue
            context_length = cache.length
            result.append(self._decode_action(memory.prefix(trajectory, t + 1), context_length,
                                              cache, hidden))
            cache.crop(context_length)
            if step.action is not None:
                teacher = self._action_inputs(memory, scene, step, step.action, complete=True)
                self._check_trace_length(cache.length + len(teacher))
                if len(teacher):
                    self.trace.incremental(teacher[None], cache)
        return result

    def save_pretrained(self, directory: str | Path) -> None:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        config = self.policy_config.to_dict()
        config.update(architecture='scene-trace-v3', tensor_schema=schema_fingerprint(),
                      trace_backbone=trace_backbone_config())
        (path / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
        torch.save(self.state_dict(), path / 'model.pt')

    @classmethod
    def from_pretrained(cls, directory: str | Path) -> 'SceneTracePolicy':
        path = Path(directory)
        raw: dict[str, Any] = json.loads((path / 'config.json').read_text())
        if raw.pop('architecture', None) != 'scene-trace-v3' or (
            raw.pop('tensor_schema', None) != schema_fingerprint()
        ) or (
            raw.pop('trace_backbone', None) != trace_backbone_config()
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
