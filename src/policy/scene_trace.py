"""Action-supervised scene summaries and causal full-history policy."""

import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, fields, replace
from functools import cached_property
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from encoding.scene_encoder import SceneInputEncoder
from encoding.scene_input import SceneInput, SceneInputAdapter, SceneRecord
from encoding.tensors import Vocabulary
from game.action_structure import ActionStructure, DemonstrationPath
from game.actions import ActionSpace
from game.observation import Observation, ProtocolError
from policy.candidate_scoring import IndexedCandidates, candidate_scores
from policy.contracts import SYMBOLS, ActionScores, schema_fingerprint
from policy.trace_backbone import TraceBackbone, TraceCache, trace_backbone_config

# These are batching budgets, not limits on an individual legal scene. A scene
# that exceeds either budget is encoded alone under the existing entity limit.
_SCENE_BATCH_SIZE = 32
_SCENE_BATCH_ENTITY_SLOTS = 8192
_SCENE_BATCH_ATTENTION_CELLS = 262144


def scene_reference_table(scene: SceneInput) -> tuple[str, ...]:
    """Scene's observation-local pointer layout, before any batch padding."""
    attached: list[str] = []

    def collect(record: SceneRecord) -> None:
        for child in record.attachments:
            attached.append(child.entity.ref)
            collect(child)

    for record in scene.records:
        collect(record)
    refs = tuple(record.entity.ref for record in (*scene.records, *scene.map_block.records))
    result = refs + tuple(attached)
    if len(result) != len(set(result)) or set(result) & set(SYMBOLS):
        raise ProtocolError('scene reference conflicts with action token identity')
    return result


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
    structure: ActionStructure | None = None
    demonstration: DemonstrationPath | None = None
    reference_table: tuple[str, ...] | None = None


@dataclass(frozen=True)
class TraceMemory:
    trajectories: tuple[tuple[TraceStep, ...], ...]
    maps: tuple[Tensor, ...]
    summaries: Tensor
    scene_indices: tuple[tuple[int, ...], ...]
    objects: tuple[Tensor, ...]
    keys: tuple[Tensor, ...]
    references: tuple[tuple[str, ...], ...]
    scene_types: tuple[str, ...] | None = None

    @cached_property
    def token_indices(self) -> tuple[dict[str, int], ...]:
        symbols = {token: i for i, token in enumerate(SYMBOLS)}
        return tuple({**symbols, **{ref: len(SYMBOLS) + i for i, ref in enumerate(refs)}}
                     for refs in self.references)

    def prefix(self, trajectory: int, steps: int) -> 'TraceMemory':
        result = replace(self, trajectories=(self.trajectories[trajectory][:steps],),
                         scene_indices=(self.scene_indices[trajectory][:steps],))
        result.__dict__['token_indices'] = self.token_indices
        return result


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
        prepared: list[TraceStep] = []
        for step, scene in zip(flat, inputs, strict=True):
            structure = step.space.structure
            if step.structure is not None:
                if step.structure != structure:
                    raise ProtocolError('preprocessed action structure does not match observation')
                structure = step.structure
            refs = scene_reference_table(scene)
            if step.reference_table is not None and step.reference_table != refs:
                raise ProtocolError('preprocessed reference table does not match scene layout')
            available_refs = set(refs)
            if any(ref not in available_refs for ref in structure.references):
                raise ProtocolError('legal option lacks an encoded entity')
            demonstration = None
            if step.action is not None and not step.space.terminal:
                if (step.demonstration is not None and
                        step.demonstration.structure is structure and
                        step.demonstration.tokens == step.action):
                    demonstration = step.demonstration
                else:
                    demonstration = structure.align_demonstration(step.action)
            if step.demonstration is not None and step.demonstration != demonstration:
                raise ProtocolError('preprocessed demonstration does not match action')
            prepared.append(replace(step, structure=structure, demonstration=demonstration,
                                    reference_table=refs))
        encoded: dict[int, _EncodedScene] = {}
        for batch in _scene_batches(inputs):
            values = self._encode_scene_batch([inputs[i] for i in batch])
            encoded.update(zip(batch, values, strict=True))
        ordered = [encoded[i] for i in range(len(flat))]
        if any(value.references != step.reference_table
               for value, step in zip(ordered, prepared, strict=True)):
            raise ProtocolError('encoded scene reference layout mismatch')
        return TraceMemory(tuple(tuple(prepared[i] for i in row) for row in indices),
                           tuple(s.maps for s in ordered),
                           torch.stack([s.summary for s in ordered]), tuple(indices),
                           tuple(s.objects for s in ordered), tuple(s.keys for s in ordered),
                           tuple(s.references for s in ordered),
                           tuple(scene.scene_type for scene in inputs))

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
        index = memory.token_indices[scene].get(token)
        if index is None:
            raise ProtocolError('unknown action reference')
        value = self.symbols.weight[index] if index < len(SYMBOLS) else (
            memory.objects[scene][index - len(SYMBOLS)])
        return value + self.roles.weight[role]

    def _scene_inputs(self, memory: TraceMemory, scene: int, step: TraceStep,
                      map_version: str | None) -> tuple[Tensor, str | None]:
        version = _map_version(step.observation)
        if version is not None and version != map_version:
            return torch.cat((memory.maps[scene], memory.summaries[scene])), version
        return memory.summaries[scene], map_version

    def _action_inputs(self, memory: TraceMemory, scene: int, step: TraceStep,
                       action: tuple[str, ...], *, complete: bool) -> Tensor:
        structure = step.structure or step.space.structure
        if (complete and step.demonstration is not None and
                step.demonstration.structure is structure and
                step.demonstration.tokens == action):
            return torch.stack([self._action_input(memory, scene, token, j)
                                for j, token in enumerate(action)])
        cursor = structure.start()
        vectors = []
        for j, token in enumerate(action):
            cursor = structure.advance(cursor, token)
            vectors.append(self._action_input(memory, scene, token, j))
        if complete:
            structure.complete_command(cursor, revision=step.space.revision)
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
                structure = step.structure or step.space.structure
                cursor = structure.start()
                branching = None if step.demonstration is None else set(
                    step.demonstration.branching_positions)
                for j, token in enumerate(action):
                    queries.append(_Query(batch, length + j - 1, scene,
                                          structure.choices(cursor) if branching is None or j in (
                                              branching) else (token,), (batch, t, j)))
                    cursor = structure.advance(cursor, token)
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
        requests = []
        resolved: dict[tuple[int, tuple[str, ...]], tuple[int, ...]] = {}
        for request in queries:
            scene, options = request.scene, request.options
            key = (scene, options)
            indices = resolved.get(key)
            if indices is None:
                try:
                    indices = tuple(memory.token_indices[scene][token] for token in options)
                except KeyError as error:
                    raise ProtocolError('legal option lacks an encoded entity') from error
                resolved[key] = indices
            requests.append(IndexedCandidates(request.batch, request.position, scene, indices))
        anchor = None
        if any(len(request.options) > 1 for request in queries):
            # The former dense heads produced zero gradients for unused heads.
            # Keep those parameters connected without evaluating any additional
            # candidate, so AdamW decay/state retain their existing semantics.
            anchor = (self.symbol_head.weight[:0].sum() + self.pointer_query.weight[:0].sum()
                      + self.pointer_key.weight[:0].sum())
            if self.symbol_head.bias is not None:
                anchor = anchor + self.symbol_head.bias[:0].sum()
        logits = candidate_scores(hidden, requests, memory.keys, self.pointer_query, self.symbol_head,
                                  gradient_anchor=anchor)
        return ActionScores(logits, tuple(q.options for q in queries))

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
        branching = [i for i, request in enumerate(queries) if len(request.options) > 1]
        total = F.cross_entropy(scores.logits[branching], labels[branching], reduction='sum') if (
            branching) else hidden.sum()*0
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
        structure = step.structure or step.space.structure
        cursor = structure.start()
        prefix: tuple[str, ...] = ()
        while options := structure.choices(cursor):
            if len(options) == 1:
                tokens, cursor = structure.advance_forced(cursor)
            else:
                if len(prefix) >= self.policy_config.max_action_tokens:
                    raise ProtocolError('action decoding resource limit exceeded')
                if cache is None:
                    scores = self.score(memory, [prefix], [step.space])
                else:
                    assert hidden is not None
                    request = _Query(0, hidden.shape[1] - 1, scene, options,
                                     (0, len(memory.trajectories[0]) - 1, len(prefix)))
                    scores = self._scores(memory, hidden, [request])
                token = scores.tokens[0][int(scores.logits[0].argmax())]
                tokens = (token,)
                cursor = structure.advance(cursor, token)
            if len(prefix) + len(tokens) > self.policy_config.max_action_tokens:
                raise ProtocolError('action decoding resource limit exceeded')
            self._check_trace_length(context_length + len(prefix) + len(tokens))
            vectors = torch.stack([self._action_input(memory, scene, token, len(prefix) + j)
                                   for j, token in enumerate(tokens)])
            prefix += tokens
            # Include the final token even when no further scoring is needed.
            if cache is not None:
                hidden = self.trace.incremental(vectors[None], cache)
        structure.complete_command(cursor, revision=step.space.revision)
        if cache is None:
            inputs, _ = self._sequence_row(memory, 0, ())
            action = self._action_inputs(memory, scene, step, prefix, complete=True)
            inputs = torch.cat((inputs, action))[None]
            padding = torch.zeros(inputs.shape[:2], dtype=torch.bool, device=self.device)
            self.trace(inputs, padding)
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
