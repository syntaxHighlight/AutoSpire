"""Endpoint-parameterized CTMC over scene-local complete-action slots.

The linear mixture path and jump-to-endpoint generator follow Eq. 3/4 and
factorization Eq. 7 of https://arxiv.org/html/2602.06138v3. Endpoint CE learns
the conditional endpoint posterior (a proper categorical scoring rule), whose
expectation gives the marginal generator. It is a project adaptation of the
paper's rate L2 objective, not an implementation of its complete QDFM algorithm.
Frozen-posterior matrix-exponential steps replace unrestricted Euler updates.
"""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from encoding.compilation import compile_inference_function, compile_training_function
from encoding.scene_encoder import SceneTransformerLayer, swiglu_dimension
from game.action_structure import ACTION_SYMBOLS, ActionCursor, ActionStructure
from game.observation import ProtocolError
from policy.complete_action import ROLES, ActionRole, CompleteActionEncoder, _positions
from policy.crystal import BOARD_SIZE, CrystalLayout

PAD = '<flow:pad>'
END = '<flow:end>'
_SPECIALS = (PAD, END, *(f'<flow:tool:{i}>' for i in range(2)),
             *(f'<flow:x:{i}>' for i in range(BOARD_SIZE)),
             *(f'<flow:y:{i}>' for i in range(BOARD_SIZE)))
FLOW_CONTRACT = 'scene-local-factorized-linear-endpoint-ce-bounded-ctmc-beam-v1'
_COORD_ROLES: tuple[ActionRole, ...] = ('tool', 'x', 'y')
type _FlowForward = Callable[[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor,
                              Tensor, Tensor, Tensor], Tensor]


def conditional_path(noise: Tensor, endpoint: int, time: float) -> Tensor:
    """Marginal linear source/endpoint mixture for one categorical slot."""
    if not 0 <= time <= 1 or not 0 <= endpoint < len(noise):
        raise ValueError('invalid Flow endpoint or time')
    result = noise * (1 - time)
    result = result.clone()
    result[endpoint] += time
    return result


def endpoint_rates(posterior: Tensor, current: int, time: float) -> Tensor:
    """Outgoing rate row, including its negative diagonal, for one slot."""
    if not 0 <= time < 1 or not 0 <= current < len(posterior):
        raise ValueError('invalid Flow current category or time')
    rates = posterior / (1 - time)
    rates = rates.clone()
    rates[current] = 0
    rates[current] = -rates.sum()
    return rates


def bounded_transition(posterior: Tensor, current: int, time: float,
                       interval: float) -> Tensor:
    """Exact frozen-posterior reset-generator step; not exact neural CTMC sampling.

    Q=rate*(1 p^T-I), so exp(dt Q)=exp(-rate dt) I +
    (1-exp(-rate dt)) 1 p^T. Self jumps cancel in Q's diagonal.
    """
    if (not 0 <= time < 1 or interval < 0 or not math.isfinite(interval)
            or not 0 <= current < len(posterior)):
        raise ValueError('invalid Flow interval or time')
    retained = math.exp(-interval / (1 - time))
    result = posterior * (1 - retained)
    result = result.clone()
    result[current] += retained
    return result


@dataclass(frozen=True)
class FlowLayout:
    """Scene-determined domains; no label, true length or operation conditions them."""

    structure: ActionStructure
    roles: tuple[ActionRole, ...]
    domains: tuple[tuple[str, ...], ...]
    crystal: CrystalLayout | None = None

    @classmethod
    def from_scene(cls, structure: ActionStructure,
                   crystal: CrystalLayout | None = None) -> 'FlowLayout':
        if structure.terminal:
            raise ProtocolError('terminal scene has no Flow layout')
        if structure.candidates is not None:
            # Include the mandatory finish slot at maximum length. All remaining
            # path slots supervise PAD for shorter labels, including cancellation.
            domain = (*(ref for ref, _ in structure.candidates), 'finish', PAD)
            count = structure.maximum + 1
            selected_role: ActionRole = 'selected'
            selection_roles: tuple[ActionRole, ...] = ('operation', *((selected_role,) * count))
            return cls(structure, selection_roles,
                       (('select_cards',), *(domain for _ in range(count))))
        roles: list[ActionRole] = ['operation']
        domains: list[tuple[str, ...]] = [structure.choices(structure.start())]
        ordinary = [tokens for tokens, _ in structure.commands
                    if not (crystal is not None and tokens[0] == 'choose_option'
                            and len(tokens) > 1 and tokens[1] in crystal.clicks)]
        for position, role in ((1, 'source'), (2, 'target')):
            refs = tuple(sorted({tokens[position] for tokens in ordinary if len(tokens) > position}))
            if refs:
                roles.append('source' if role == 'source' else 'target')
                domains.append((*refs, PAD))
        if crystal is not None:
            for axis, role in enumerate(_COORD_ROLES):
                values = sorted({coordinate[axis] for coordinate in crystal.clicks.values()})
                roles.append(role)
                domains.append((*(f'<flow:{role}:{i}>' for i in values), PAD))
        # Explicit end belongs to the representation even for objectless commands.
        # It is constant by this scene's protocol and contributes exactly zero CE.
        roles.append('stop')
        domains.append((END,))
        return cls(structure, tuple(roles), tuple(domains), crystal)

    def tokens(self, action: tuple[str, ...]) -> tuple[str, ...]:
        """Encode one complete command, including true-length-dependent PAD."""
        self.structure.complete_command(self.structure.cursor(action), revision=self.structure.revision)
        if self.structure.candidates is not None:
            return (*action, *((PAD,) * (len(self.domains) - len(action))))
        values = {'operation': action[0], 'stop': END}
        if (self.crystal is not None and action[0] == 'choose_option' and
                len(action) > 1 and action[1] in self.crystal.clicks):
            for role, value in zip(('tool', 'x', 'y'), self.crystal.clicks[action[1]], strict=True):
                values[role] = f'<flow:{role}:{value}>'
        else:
            for role, token in zip(('source', 'target'), action[1:]):
                values[role] = token
        return tuple(values.get(role, PAD) for role in self.roles)

    def target(self, action: tuple[str, ...]) -> tuple[int, ...]:
        return tuple(domain.index(token) for domain, token in zip(
            self.domains, self.tokens(action), strict=True))

    def decode(self, scores: Tensor, *, beam_width: int) -> tuple[tuple[str, ...], bool]:
        """Bounded legal-prefix search; internal noisy states never reach the engine.

        Stable expansion uses the grammar's public-command tie ranks. A bounded
        search can lose a globally best path, so the score is not a joint policy
        likelihood. The deterministic completion path reports fallback explicitly.
        """
        if beam_width < 1:
            raise ValueError('Flow beam width must be positive')
        rows = scores.detach().float().cpu().tolist()
        indices = [{token: i for i, token in enumerate(domain)} for domain in self.domains]
        roles = {role: i for i, role in enumerate(self.roles)}

        def increment(prefix: tuple[str, ...], token: str) -> float:
            if not prefix or self.structure.candidates is not None:
                slot = len(prefix)
                return float(rows[slot][indices[slot][token]])
            if (len(prefix) == 1 and self.crystal is not None and prefix[0] == 'choose_option'
                    and token in self.crystal.clicks):
                return sum(float(rows[roles[role]][indices[roles[role]][f'<flow:{role}:{coordinate}>']])
                           for role, coordinate in zip(_COORD_ROLES, self.crystal.clicks[token], strict=True))
            slot = roles['source' if len(prefix) == 1 else 'target']
            return float(rows[slot][indices[slot][token]])

        def completed_score(prefix: tuple[str, ...], partial: float) -> float:
            if self.structure.candidates is not None:
                return partial + sum(float(rows[slot][indices[slot][PAD]])
                                     for slot in range(len(prefix), len(self.domains)))
            return sum(float(row[index]) for row, index in zip(rows, self.target(prefix), strict=True))

        beams: list[tuple[tuple[str, ...], ActionCursor, float, tuple[int, ...]]] = [
            ((), self.structure.start(), 0.0, ())]
        complete: list[tuple[tuple[str, ...], float, tuple[int, ...]]] = []
        depth = (self.structure.maximum + 2 if self.structure.candidates is not None
                 else max(len(tokens) for tokens, _ in self.structure.commands))
        for _ in range(depth + 1):
            expanded: list[tuple[tuple[str, ...], ActionCursor, float, tuple[int, ...]]] = []
            for prefix, cursor, partial, rank in beams:
                options = self.structure.choices(cursor)
                if not options:
                    complete.append((prefix, completed_score(prefix, partial), rank))
                    continue
                ranks = self.structure.greedy_ranks(cursor)
                order = sorted(range(len(options)), key=ranks.__getitem__)
                for index in order:
                    token = options[index]
                    expanded.append(((*prefix, token), self.structure.advance(cursor, token),
                                     partial + increment(prefix, token), (*rank, ranks[index])))
            expanded.sort(key=lambda item: (-item[2], item[3]))
            beams = expanded[:beam_width]
            if not beams:
                break
        if complete:
            complete.sort(key=lambda item: (-item[1], item[2]))
            return complete[0][0], False
        # Grammar is finite and validated. Complete its best public-command branch
        # without resampling, truncating choices, or changing the scene's capacity.
        prefix = ()
        cursor = self.structure.start()
        for _ in range(depth + 1):
            options = self.structure.choices(cursor)
            if not options:
                self.structure.complete_command(cursor, revision=self.structure.revision)
                return prefix, True
            token = options[min(range(len(options)), key=self.structure.greedy_ranks(cursor).__getitem__)]
            prefix = (*prefix, token)
            cursor = self.structure.advance(cursor, token)
        raise ProtocolError('Flow grammar has no bounded complete action')


class FlowActionHead(nn.Module):
    """All noisy slots interact bidirectionally and read the current Scene bank."""

    def __init__(self, dimension: int, object_dimension: int, context_dimension: int,
                 heads: int, layers: int) -> None:
        super().__init__()
        self.dimension = dimension
        self.operations = nn.Embedding(len(ACTION_SYMBOLS), dimension)
        self.specials = nn.Embedding(len(_SPECIALS), dimension)
        self.objects = nn.Linear(object_dimension, dimension, bias=False)
        self.context = nn.Linear(context_dimension, dimension, bias=False)
        self.roles = nn.Embedding(len(ROLES), dimension)
        self.time = nn.Sequential(nn.Linear(3, dimension), nn.SiLU(), nn.Linear(dimension, dimension))
        self.cross_attention = nn.MultiheadAttention(dimension, heads, dropout=0, batch_first=True)
        self.layers = nn.ModuleList()
        for _ in range(layers):
            layer = SceneTransformerLayer(dimension, heads, swiglu_dimension(dimension))
            # Flow keeps its own parameters and residual scale; only the basic
            # Scene block is shared. Slot attention always uses Torch SDPA.
            layer.attention_backend = 'sdpa'
            self.layers.append(layer)
        self.norm = nn.LayerNorm(dimension)
        self.output = nn.Linear(dimension, dimension, bias=False)
        self._compiled_training: _FlowForward | None = None
        self._compiled_inference: _FlowForward | None = None

    def set_compilation(self, enabled: bool) -> None:
        """Use the existing query-head compiler boundary for endpoint tensors."""
        self._compiled_training = (compile_training_function(
            self._tensor_forward, device=self.operations.weight.device, retain_graph=True)
            if enabled else None)
        self._compiled_inference = (compile_inference_function(
            self._tensor_forward, device=self.operations.weight.device) if enabled else None)

    def candidate_embeddings(self, layout: FlowLayout, objects: Tensor,
                             references: tuple[str, ...]) -> tuple[Tensor, tuple[tuple[int, ...], ...]]:
        """Select scene-local categories from this forward's projected object bank."""
        indices = {ref: i for i, ref in enumerate(references)}
        tokens = tuple(dict.fromkeys(token for domain in layout.domains for token in domain))
        token_indices = {token: i for i, token in enumerate(tokens)}
        values = []
        for token in tokens:
            if token in ACTION_SYMBOLS:
                values.append(self.operations.weight[ACTION_SYMBOLS.index(token)])
            elif token in _SPECIALS:
                values.append(self.specials.weight[_SPECIALS.index(token)])
            elif token in indices:
                values.append(objects[indices[token]])
            else:
                raise ProtocolError('Flow candidate lacks a current Scene representation')
        domains = []
        for domain in layout.domains:
            domains.append(tuple(token_indices[token] for token in domain))
        return torch.stack(values), tuple(domains)

    def forward(self, contexts: Tensor, candidates: Tensor, category_valid: Tensor,
                role_ids: Tensor, slot_valid: Tensor, noisy: Tensor, times: Tensor,
                objects: Tensor, object_valid: Tensor) -> Tensor:
        """Return endpoint logits [batch,slot,category]; padding is scene-external."""
        function: _FlowForward = self._tensor_forward
        if self.training and torch.is_grad_enabled() and self._compiled_training is not None:
            function = self._compiled_training
        elif not self.training and not torch.is_grad_enabled() and self._compiled_inference is not None:
            function = self._compiled_inference
        return function(contexts, candidates, category_valid, role_ids, slot_valid, noisy,
                        times, objects, object_valid)

    def _tensor_forward(self, contexts: Tensor, candidates: Tensor, category_valid: Tensor,
                        role_ids: Tensor, slot_valid: Tensor, noisy: Tensor, times: Tensor,
                        objects: Tensor, object_valid: Tensor) -> Tensor:
        batch, _, width = candidates.shape
        slots = noisy.shape[1]
        selected = candidates.gather(1, noisy[:, :, None].expand(batch, slots, width))
        time_input = torch.stack((times, torch.sin(math.pi * times), torch.cos(math.pi * times)), -1)
        values = (selected + self.roles(role_ids) + _positions(slots, width, selected)[None]
                  + self.time(time_input.to(contexts.dtype))[:, None] + self.context(contexts)[:, None])
        # Always include a state key, so objectless scenes never have all keys masked.
        keys = torch.cat((self.context(contexts)[:, None], objects), 1)
        valid = torch.cat((torch.ones((batch, 1), dtype=torch.bool, device=contexts.device), object_valid), 1)
        values = values + self.cross_attention(values, keys, keys, key_padding_mask=~valid,
                                               need_weights=False)[0]
        for layer in self.layers:
            values = layer(values, src_key_padding_mask=~slot_valid)
        logits = torch.einsum('bsd,bcd->bsc', self.output(self.norm(values)), candidates) / math.sqrt(width)
        return logits.float().masked_fill(~category_valid, -float('inf'))


class CurrentActionEncoder(nn.Module):
    """Independent trainable complete-current-action path for Q, including the last action."""

    def __init__(self, dimension: int, object_dimension: int) -> None:
        super().__init__()
        self.operations = nn.Embedding(len(ACTION_SYMBOLS), dimension)
        self.objects = nn.Linear(object_dimension, dimension, bias=False)
        self.tool = nn.Embedding(2, dimension)
        self.x = nn.Embedding(BOARD_SIZE, dimension)
        self.y = nn.Embedding(BOARD_SIZE, dimension)
        self.encoder = CompleteActionEncoder(dimension, input_dimension=dimension)

    def forward(self, layouts: Sequence[FlowLayout], actions: Sequence[tuple[str, ...]],
                objects: Sequence[Tensor], references: Sequence[tuple[str, ...]]) -> Tensor:
        values: list[Tensor] = []
        roles: list[tuple[ActionRole, ...]] = []
        object_rows: list[Tensor] = []
        object_counts: list[int] = []
        for layout, action, bank, refs in zip(layouts, actions, objects, references, strict=True):
            layout.structure.complete_command(layout.structure.cursor(action), revision=layout.structure.revision)
            row = [self.operations.weight[ACTION_SYMBOLS.index(action[0])]]
            row_roles: list[ActionRole] = ['operation']
            count = 0
            if (layout.crystal is not None and action[0] == 'choose_option'
                    and len(action) > 1 and action[1] in layout.crystal.clicks):
                row.extend(embedding.weight[index] for embedding, index in zip(
                    (self.tool, self.x, self.y), layout.crystal.clicks[action[1]], strict=True))
                row_roles.extend(('tool', 'x', 'y'))
            else:
                indices = []
                for position, token in enumerate(action[1:]):
                    if token == 'finish':
                        continue  # count and stop are encoded by CompleteActionEncoder.
                    indices.append(refs.index(token))
                    row_roles.append('selected' if action[0] == 'select_cards'
                                     else 'source' if position == 0 else 'target')
                count = len(indices)
                if indices:
                    object_rows.append(bank[indices])
            values.append(torch.stack(row))
            roles.append(tuple(row_roles))
            object_counts.append(count)
        # Q needs only objects used by the current labels, not the whole Scene.
        # Gather before the single projection; operation/crystal-only actions
        # leave object parameters unused, including their None gradients.
        if object_rows:
            projected = self.objects(torch.cat(object_rows, dim=0))
            values = [torch.cat((row, objects), dim=0) for row, objects in zip(
                values, projected.split(object_counts), strict=True)]
        encoded: Tensor = self.encoder(values, roles)
        return encoded
