"""Complete-action grammar metadata independent of learned model state.

The public ``project`` adapter imports MLX only when consuming model scores;
preparation uses CPU-only semantics and targets.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from game.action_structure import ActionCursor, ActionStructure
from game.observation import ProtocolError
from policy.host_flow_inputs import CANCEL, END, PAD, SELECTED, SUBMIT, UNSELECTED
from policy.mlx_actions import ActionSemantics
from policy.mlx_crystal import COORDINATE_ROLES, CrystalActions, coordinate_token

if TYPE_CHECKING:
    import mlx.core as mx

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
        import mlx.core as mx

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


