"""Complete-action grammar metadata independent of learned model state.

The public ``project`` adapter imports MLX only when consuming model scores;
preparation uses CPU-only semantics and targets.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from game.action_structure import ActionCursor, ActionStructure
from game.observation import ProtocolError
from policy.host_flow_inputs import CANCEL, END, NULL, PAD, SELECTED, SUBMIT, UNSELECTED
from policy.mlx_actions import ActionSemantics
from policy.mlx_crystal import CrystalActions, coordinate_token, crystal_actions

if TYPE_CHECKING:
    import mlx.core as mx


@dataclass(frozen=True)
class ProjectionDiagnostics:
    """One observed decoder result; projection is distinct from recovery."""

    projected: bool
    fallback: bool
    method: str
    visible_edits: int = 0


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
    def from_structure(cls, structure: ActionStructure) -> 'ActionLayout':
        if structure.terminal:
            raise ProtocolError('terminal scene has no MLX Flow action')
        if structure.candidates is not None:
            if structure.selection_order == 'unordered':
                mode = (SUBMIT, CANCEL) if structure.minimum > 0 and structure.cancelable else (SUBMIT,)
                return cls(structure, ('selection_mode', *('selected' for _ in structure.candidates)),
                           (mode, *((UNSELECTED, SELECTED) for _ in structure.candidates)))
            # Maximum selections plus mandatory finish; shorter labels supervise
            # every remaining capacity slot as PAD, independently of label length.
            domain = (*(ref for ref, _ in structure.candidates), END, PAD)
            capacity = structure.maximum + 1
            return cls(structure, ('operation', *('selected' for _ in range(capacity))),
                       (('select_cards',), *(domain for _ in range(capacity))))
        crystal = crystal_actions(structure)
        ordinary = [tokens for tokens, _ in structure.commands
                    if not (crystal is not None and tokens[0] == 'choose_option'
                            and len(tokens) > 1 and tokens[1] in crystal.clicks)]
        operations = tuple(dict.fromkeys(tokens[0] for tokens in ordinary))
        if crystal is not None:
            operations = (*operations, *(coordinate_token('tool', value)
                           for value in sorted({point[0] for point in crystal.clicks.values()})))
            axes = tuple((*(coordinate_token(role, value) for value in range(11)),
                          *sorted({tokens[position] for tokens in ordinary if len(tokens) > position}), NULL)
                         for position, role in ((1, 'x'), (2, 'y')))
            return cls(structure, ('operation', 'x', 'y'), (operations, *axes), crystal)
        domains = tuple((*sorted({tokens[position] for tokens in ordinary
                                  if len(tokens) > position}), NULL)
                        for position in (1, 2))
        return cls(structure, ('operation', 'source', 'target'), (operations, *domains))

    def target(self, action: tuple[str, ...]) -> tuple[int, ...]:
        semantic = self.semantics(action)
        if self.unordered:
            selected = set(semantic.references)
            return (int(semantic.cancelled), *(int(ref in selected) for ref in self.candidate_references))
        if self.structure.candidates is not None:
            path = (*action[:-1], END, *(PAD for _ in range(len(self.roles) - len(action))))
            return tuple(domain.index(token) for domain, token in zip(self.domains, path, strict=True))
        tokens = {'operation': semantic.operation, **dict(zip(
            semantic.roles, semantic.references, strict=True))}
        if semantic.coordinates is not None:
            tool, x, y = semantic.coordinates
            tokens = {'operation': coordinate_token('tool', tool),
                      'x': coordinate_token('x', x), 'y': coordinate_token('y', y)}
        if self.crystal is not None and semantic.coordinates is None:
            tokens['x'], tokens['y'] = tokens.get('source', NULL), tokens.get('target', NULL)
        return tuple(domain.index(tokens.get(role, NULL))
                     for role, domain in zip(self.roles, self.domains, strict=True))

    def project(self, log_scores: mx.array, *, beam_width: int = 32,
                on_projection: Callable[[ProjectionDiagnostics], None] | None = None,
                visible: Sequence[int] | None = None
                ) -> tuple[tuple[str, ...], mx.array]:
        """Score only enumerated legal commands, including each scene-capacity PAD.

        Ordinary commands are already explicit in the grammar; this creates no
        new Cartesian product and never sends internal noisy slots to the game.
        """
        import mlx.core as mx

        if type(beam_width) is not int or beam_width < 1:
            raise ValueError('Flow projection beam width must be positive')
        rows: list[list[float]] = np.asarray(log_scores, dtype=np.float32).tolist()
        known = tuple(visible) if visible is not None else (-1,) * len(self.roles)
        if (len(known) != len(self.roles) or any(value < -1 or value >= len(domain)
                for value, domain in zip(known, self.domains, strict=True))):
            raise ProtocolError('visible action fields do not match the current layout')

        def finish(action: tuple[str, ...]) -> tuple[tuple[str, ...], mx.array]:
            indices = self.target(action)
            if not all(math.isfinite(rows[slot][index]) for slot, index in enumerate(indices)):
                raise ProtocolError('complete action projection requires a finite legal score')
            if on_projection is not None:
                independent = tuple(max(range(len(domain)), key=rows[slot].__getitem__)
                                    for slot, domain in enumerate(self.domains))
                method = (f'ordered_beam{beam_width}' if self.structure.candidates is not None
                          and not self.unordered else self.projection_method)
                # This decoder has no substitute-command recovery branch.
                # Failed projection raises; every successful result records the
                # actual branch rather than assuming a workflow-wide zero.
                edits = sum(value != -1 and value != index
                            for value, index in zip(known, indices, strict=True))
                on_projection(ProjectionDiagnostics(independent != indices, False, method, edits))
            target = mx.array(indices)
            return action, mx.take_along_axis(log_scores, target[:, None], axis=-1).sum()

        if self.unordered:
            action = self._project_set(rows)
            return finish(action)
        if self.structure.candidates is not None:
            action = self._project_selection(rows, beam_width=beam_width, visible=known)
            return finish(action)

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
        return finish(actions[best])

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

    def _project_selection(self, rows: list[list[float]], *, beam_width: int = 32,
                           visible: tuple[int, ...]
                           ) -> tuple[str, ...]:
        """Bound search paths, never legal candidates or the complete command.

        Every active prefix considers every grammar choice. Completed paths
        include all PAD scores, so early finish competes at the same capacity.
        This is a bounded endpoint-score search, not an action likelihood.
        """
        indices = [{token: index for index, token in enumerate(domain)} for domain in self.domains]
        desired = tuple(domain[value] if value != -1 else None
                        for value, domain in zip(visible, self.domains, strict=True))
        candidates = set(self.candidate_references)
        counts = tuple(count for count in range(self.structure.maximum + 1)
                       if count >= self.structure.minimum or count == 0 and self.structure.cancelable)

        def minimum_edits(prefix: tuple[str, ...]) -> int:
            # Every remaining selection position has the same instance domain.
            # For each legal END location, the maximum number of future copies
            # is the number of distinct, still available requested references,
            # plus matching END/PAD fields. These matches can always be filled
            # with distinct remaining instances; no permutations are enumerated.
            start = len(prefix)
            used = set(prefix[1:])
            edits = sum(want is not None and want != token
                        for want, token in zip(desired[:start], prefix, strict=True))
            remaining = sum(want is not None for want in desired[start:])
            most = max(len({want for want in desired[start:count + 1]
                            if want in candidates and want not in used})
                       + int(desired[count + 1] == END)
                       + sum(want == PAD for want in desired[count + 2:])
                       for count in counts if count + 1 >= start)
            return edits + remaining - most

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
                    score = partial + rows[slot][indices[slot][END if token == 'finish' else token]]
                    order = (*rank, tie)
                    if not self.structure.choices(following):
                        score += sum(rows[tail][indices[tail][PAD]]
                                     for tail in range(slot + 1, len(self.roles)))
                        complete.append((action, score, order))
                    else:
                        expanded.append((action, following, score, order))
            # The completion bound prevents a narrow beam from discarding
            # every prefix that preserves feasible known fields. Only the
            # secondary MASK-score optimization remains a bounded search.
            expanded.sort(key=lambda item: (minimum_edits(item[0]), -item[2], item[3]))
            beams = expanded[:beam_width]
            if not beams:
                break
        if not complete:
            raise ProtocolError('selection Flow grammar has no complete action')
        return min(complete, key=lambda item: (-item[1], item[2]))[0]


