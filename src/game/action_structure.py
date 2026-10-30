"""Immutable, observation-local action grammar shared by data and inference.

Commands are copied into JSON strings: a caller cannot mutate a built grammar.
Only enumerated ordinary paths are stored; no action products are generated.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cached_property
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from game.action_ir import ActionParameter, action_parameters, validate_parameters
from game.selection_order import SELECTION_ORDER_SCHEMA, SelectionOrder
from game.wire import ProtocolError

if TYPE_CHECKING:
    from game.actions import ActionSpace

ACTION_STRUCTURE_SCHEMA = 'autospire-action-structure-v3'
GREEDY_TIE_BREAK_VERSION = 'public-command-v1'
ACTION_SYMBOLS = (
    'buy_card', 'buy_potion', 'buy_relic', 'choose_option', 'discard_potion',
    'end_turn', 'finish', 'leave_room', 'leave_rewards', 'take_reward', 'skip_reward',
    'play_card', 'remove_card', 'select_bundle', 'select_card_reward', 'select_cards',
    'select_map_node', 'select_reward_alternative', 'use_potion',
)


def _public_command_key(value: object) -> tuple[object, ...]:
    """Compare public JSON values structurally, including numeric indices."""
    if value is None:
        return ('null',)
    if isinstance(value, dict):
        return ('object', tuple((key, _public_command_key(item))
                                for key, item in sorted(value.items())))
    if isinstance(value, list):
        return ('array', tuple(_public_command_key(item) for item in value))
    if isinstance(value, (bool, int, float, str)):
        return (type(value).__name__, value)
    raise ProtocolError('invalid public command value')


@dataclass(frozen=True)
class DemonstrationPath:
    tokens: tuple[str, ...]
    branching_positions: tuple[int, ...]
    structure: 'ActionStructure | None' = field(
        init=False, default=None, repr=False, compare=False)


@dataclass(frozen=True)
class _Node:
    edges: tuple[tuple[str, int], ...]
    command: int | None = None


@dataclass(frozen=True)
class ActionCursor:
    structure: 'ActionStructure'
    node: int = 0
    selected: tuple[str, ...] = ()
    started: bool = False
    finished: bool = False


@dataclass(frozen=True)
class ActionStructure:
    revision: str
    nodes: tuple[_Node, ...]
    commands: tuple[tuple[tuple[str, ...], str], ...]
    terminal: bool = False
    candidates: tuple[tuple[str, int], ...] | None = None
    minimum: int = 0
    maximum: int = 0
    cancelable: bool = False
    selection_order: SelectionOrder = 'unknown'
    parameters: tuple[tuple[ActionParameter, ...], ...] = ()

    @cached_property
    def _parameters_by_action(self) -> Mapping[tuple[str, ...], tuple[ActionParameter, ...]]:
        return MappingProxyType({tokens: parameters for (tokens, _), parameters in zip(
            self.commands, self.parameters, strict=True)})

    def parameters_for(self, action: tuple[str, ...]) -> tuple[ActionParameter, ...]:
        return self._parameters_by_action[action]

    @cached_property
    def references(self) -> tuple[str, ...]:
        return tuple(sorted({token for tokens, _ in self.commands for token in tokens
                             if token not in ACTION_SYMBOLS} | {
                                 ref for ref, _ in self.candidates or ()}))

    @cached_property
    def _candidate_indices(self) -> Mapping[str, int]:
        return MappingProxyType(dict(self.candidates or ()))

    def start(self) -> ActionCursor:
        return ActionCursor(self)

    def _check(self, cursor: ActionCursor) -> None:
        if cursor.structure is not self:
            raise ProtocolError('action cursor belongs to another observation')
        if self.candidates is None:
            if (type(cursor.node) is not int or not 0 <= cursor.node < len(self.nodes)
                    or cursor.selected or cursor.started or cursor.finished):
                raise ProtocolError('invalid action cursor')
        else:
            selected = cursor.selected
            if (cursor.node != 0 or type(cursor.started) is not bool
                    or type(cursor.finished) is not bool
                    or (not cursor.started and (selected or cursor.finished))
                    or len(selected) != len(set(selected)) or len(selected) > self.maximum
                    or any(ref not in self._candidate_indices for ref in selected)
                    or (cursor.finished and len(selected) < self.minimum
                        and not (self.cancelable and not selected))):
                raise ProtocolError('invalid selection cursor')

    def choices(self, cursor: ActionCursor) -> tuple[str, ...]:
        self._check(cursor)
        if self.terminal:
            return ()
        if self.candidates is not None:
            if cursor.finished:
                return ()
            if not cursor.started:
                return ('select_cards',)
            selected = set(cursor.selected)
            options = {ref for ref, _ in self.candidates if ref not in selected} if (
                len(selected) < self.maximum) else set()
            if len(selected) >= self.minimum or (self.cancelable and not selected):
                options.add('finish')
            return tuple(sorted(options))
        return tuple(token for token, _ in self.nodes[cursor.node].edges)

    @cached_property
    def _greedy_node_ranks(self) -> tuple[tuple[int, ...], ...]:
        # Keep the serialized tree and cached option/target indices unchanged.
        # Each branch inherits its least public command, independently of refs.
        command_order = sorted(range(len(self.commands)), key=lambda index:
                               _public_command_key(json.loads(self.commands[index][1])))
        command_ranks = {index: rank for rank, index in enumerate(command_order)}
        descendants = [0] * len(self.nodes)
        ranks: list[tuple[int, ...]] = [()] * len(self.nodes)
        for index in reversed(range(len(self.nodes))):
            node = self.nodes[index]
            if node.command is not None:
                descendants[index] = command_ranks[node.command]
            elif node.edges:
                values = [descendants[target] for _, target in node.edges]
                order = sorted(range(len(values)), key=values.__getitem__)
                positions = {slot: rank for rank, slot in enumerate(order)}
                ranks[index] = tuple(positions[slot] for slot in range(len(values)))
                descendants[index] = min(values)
        return tuple(ranks)

    def greedy_ranks(self, cursor: ActionCursor) -> tuple[int, ...]:
        """Stable exact-tie ranks in the unchanged legal option order.

        Ordinary branches compare their minimum public complete command. Card
        selection compares numeric candidate indices, with finish after objects.
        """
        options = self.choices(cursor)
        if self.candidates is None:
            return self._greedy_node_ranks[cursor.node]
        order = sorted(range(len(options)), key=lambda slot: (
            options[slot] == 'finish', self._candidate_indices.get(options[slot], 0)))
        positions = {slot: rank for rank, slot in enumerate(order)}
        return tuple(positions[slot] for slot in range(len(options)))

    def advance(self, cursor: ActionCursor, token: str) -> ActionCursor:
        if token not in self.choices(cursor):
            raise ProtocolError('illegal action prefix')
        if self.candidates is not None:
            return ActionCursor(self, selected=cursor.selected + (token,) if (
                cursor.started and token != 'finish') else cursor.selected,
                started=True, finished=cursor.started and token == 'finish')
        node = next(target for candidate, target in self.nodes[cursor.node].edges
                    if candidate == token)
        return ActionCursor(self, node)

    def advance_forced(self, cursor: ActionCursor) -> tuple[tuple[str, ...], ActionCursor]:
        forced: list[str] = []
        while len(options := self.choices(cursor)) == 1:
            forced.append(options[0])
            cursor = self.advance(cursor, options[0])
        return tuple(forced), cursor

    def cursor(self, prefix: tuple[str, ...]) -> ActionCursor:
        cursor = self.start()
        for token in prefix:
            cursor = self.advance(cursor, token)
        return cursor

    def complete_command(self, cursor: ActionCursor, *, revision: str) -> dict[str, Any]:
        self._check(cursor)
        if self.terminal:
            raise ProtocolError('terminal state has no action')
        if revision != self.revision:
            raise ProtocolError('stale action revision')
        if self.candidates is not None:
            if not cursor.finished:
                raise ProtocolError('incomplete action prefix')
            indices = dict(self.candidates)
            return {'cmd': 'action', 'action': 'select_cards',
                    'args': {'indices': ','.join(
                        str(indices[ref]) for ref in self.canonical_selected(cursor.selected))}}
        command = self.nodes[cursor.node].command
        if command is None:
            raise ProtocolError('incomplete action prefix')
        result: dict[str, Any] = json.loads(self.commands[command][1])
        return result

    def canonical_selected(self, selected: tuple[str, ...]) -> tuple[str, ...]:
        """Use native indices only as the wire order for a proven unordered set."""
        if self.selection_order == 'unordered':
            return tuple(sorted(selected, key=self._candidate_indices.__getitem__))
        return selected

    def align_demonstration(self, action: tuple[str, ...]) -> DemonstrationPath:
        cursor = self.start()
        branching: list[int] = []
        for j, token in enumerate(action):
            try:
                if len(self.choices(cursor)) > 1:
                    branching.append(j)
                cursor = self.advance(cursor, token)
            except ProtocolError as error:
                raise ProtocolError(f'{error}; action position {j}') from error
        try:
            self.complete_command(cursor, revision=self.revision)
        except ProtocolError as error:
            raise ProtocolError(f'{error}; action position {len(action)}') from error
        path = DemonstrationPath(action, tuple(branching))
        # Binding certifies successful alignment. Constructor/replace callers
        # receive unbound paths, which policy encode must validate again.
        object.__setattr__(path, 'structure', self)
        return path

    def to_dict(self) -> dict[str, Any]:
        return {'schema': ACTION_STRUCTURE_SCHEMA, 'revision': self.revision,
                'terminal': self.terminal,
                'nodes': [{'edges': [[token, target] for token, target in node.edges],
                           'command': node.command} for node in self.nodes],
                'commands': [{'tokens': list(tokens), 'command': json.loads(command),
                              'parameters': [item.to_dict() for item in parameters]}
                             for (tokens, command), parameters in zip(
                                 self.commands, self.parameters, strict=True)],
                'selection': None if self.candidates is None else {
                    'candidates': [{'ref': ref, 'index': index} for ref, index in self.candidates],
                    'min_select': self.minimum, 'max_select': self.maximum,
                    'cancelable': self.cancelable,
                    'parameter_role': 'selected',
                    'selection_order_schema': SELECTION_ORDER_SCHEMA,
                    'selection_order': self.selection_order}}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> 'ActionStructure':
        from game.actions import CardSelection

        try:
            if data['schema'] != ACTION_STRUCTURE_SCHEMA:
                raise ProtocolError('unsupported action structure schema')
            entries = data['commands']
            commands = {tuple(entry['tokens']): entry['command'] for entry in entries}
            if len(commands) != len(entries):
                raise ProtocolError('duplicate action sequence')
            raw_selection = data['selection']
            selection = None if raw_selection is None else CardSelection.parse(raw_selection)
            revision, terminal = data['revision'], data['terminal']
            if not isinstance(revision, str) or not revision or type(terminal) is not bool:
                raise ProtocolError('invalid action structure identity')
            nodes = []
            for entry in data['nodes']:
                edge_list = entry['edges']
                if any(not isinstance(edge, list) or len(edge) != 2 or
                       not isinstance(edge[0], str) or not edge[0] or type(edge[1]) is not int
                       for edge in edge_list):
                    raise ProtocolError('invalid action structure edge')
                edges = tuple((edge[0], edge[1]) for edge in edge_list)
                command = entry['command']
                if command is not None and type(command) is not int:
                    raise ProtocolError('invalid action structure command index')
                if tuple(sorted(edges)) != edges or len(dict(edges)) != len(edges):
                    raise ProtocolError('invalid action structure edge ordering')
                nodes.append(_Node(edges, command))
            result = cls(revision, tuple(nodes), tuple(
                (tokens, json.dumps(command, sort_keys=True, separators=(',', ':')))
                for tokens, command in commands.items()), terminal,
                None if selection is None else tuple(sorted(selection.candidates.items())),
                0 if selection is None else selection.minimum,
                0 if selection is None else selection.maximum,
                False if selection is None else selection.cancelable,
                'unknown' if selection is None else selection.selection_order,
                tuple(tuple(ActionParameter.from_dict(item) for item in entry['parameters'])
                      for entry in entries))
            result._validate_loaded()
            canonical = result.to_dict()
            if canonical != data:
                raise ProtocolError('action structure is not canonical')
            return result
        except (KeyError, TypeError, ValueError, AttributeError) as error:
            raise ProtocolError(f'invalid action structure: {error}') from error

    def _validate_loaded(self) -> None:
        """Validate stored nodes directly without reconstructing a prefix tree."""
        if self.candidates is not None:
            if self.nodes or self.commands or self.terminal or any(
                ref in ACTION_SYMBOLS for ref, _ in self.candidates):
                raise ProtocolError('invalid selection structure')
            return
        if not self.nodes:
            raise ProtocolError('action structure has no root')
        if self.terminal:
            if self.commands or self.nodes != (_Node(()),):
                raise ProtocolError('invalid terminal action structure')
            return
        if not self.commands:
            raise ProtocolError('nonterminal action space is empty')
        if len(self.parameters) != len(self.commands):
            raise ProtocolError('action parameters do not match command count')
        if len({command for _, command in self.commands}) != len(self.commands):
            raise ProtocolError('duplicate native command')
        parents: set[int] = set()
        endings: set[int] = set()
        for i, node in enumerate(self.nodes):
            if node.edges and node.command is not None:
                raise ProtocolError('ambiguous action termination')
            if not node.edges:
                if (node.command is None or not 0 <= node.command < len(self.commands)
                        or node.command in endings):
                    raise ProtocolError('invalid action leaf')
                endings.add(node.command)
            for _, target in node.edges:
                if not i < target < len(self.nodes) or target in parents:
                    raise ProtocolError('action structure is not a tree')
                parents.add(target)
        if parents != set(range(1, len(self.nodes))) or endings != set(range(len(self.commands))):
            raise ProtocolError('action structure has unreachable nodes or commands')
        for index, (tokens, command) in enumerate(self.commands):
            if not tokens or tokens[0] not in ACTION_SYMBOLS:
                raise ProtocolError('unknown action token')
            validate_parameters(tokens[0], tokens[1:], self.parameters[index])
            cursor = self.cursor(tokens)
            if self.nodes[cursor.node].command != index:
                raise ProtocolError('action path does not match stored command')
            raw = json.loads(command)
            if (not isinstance(raw, dict) or set(raw) != {'cmd', 'action', 'args'}
                    or raw['cmd'] != 'action' or raw['action'] != tokens[0]
                    or not isinstance(raw['args'], dict)):
                raise ProtocolError('invalid stored native command')


def build_action_structure(space: 'ActionSpace') -> ActionStructure:
    if not isinstance(space.revision, str) or not space.revision:
        raise ProtocolError('missing action revision')
    if type(space.terminal) is not bool:
        raise ProtocolError('invalid terminal decision')
    if space.terminal and (space.commands or space.selection is not None):
        raise ProtocolError('invalid terminal decision')
    if not space.terminal and not space.commands and space.selection is None:
        raise ProtocolError('nonterminal action space is empty')
    if space.selection is not None:
        from game.actions import CardSelection

        if space.commands:
            raise ProtocolError('selection prompt conflicts with commands')
        selection = space.selection
        checked = CardSelection.parse({
            'candidates': [{'ref': ref, 'index': index}
                           for ref, index in selection.candidates.items()],
            'min_select': selection.minimum, 'max_select': selection.maximum,
            'cancelable': selection.cancelable,
            'selection_order_schema': SELECTION_ORDER_SCHEMA,
            'selection_order': selection.selection_order,
        })
        if any(ref in ACTION_SYMBOLS for ref in checked.candidates):
            raise ProtocolError('selection candidate conflicts with action symbol')
        return ActionStructure(space.revision, (), (), candidates=tuple(sorted(
            checked.candidates.items())), minimum=checked.minimum, maximum=checked.maximum,
            cancelable=checked.cancelable, selection_order=checked.selection_order)
    edges: list[dict[str, int]] = [{}]
    endings: dict[int, int] = {}
    commands: list[tuple[tuple[str, ...], str]] = []
    parameters: list[tuple[ActionParameter, ...]] = []
    native_commands: set[str] = set()
    for tokens, command in sorted(space.commands.items()):
        if not tokens or not all(isinstance(token, str) and token for token in tokens):
            raise ProtocolError('malformed action tokens')
        if tokens[0] not in ACTION_SYMBOLS:
            raise ProtocolError('unknown action token')
        node = 0
        for token in tokens:
            if node in endings:
                raise ProtocolError('ambiguous action termination')
            if token not in edges[node]:
                edges[node][token] = len(edges)
                edges.append({})
            node = edges[node][token]
        if edges[node] or node in endings:
            raise ProtocolError('ambiguous action termination')
        endings[node] = len(commands)
        native_command = json.dumps(command, sort_keys=True, separators=(',', ':'))
        if native_command in native_commands:
            raise ProtocolError('duplicate native command')
        native_commands.add(native_command)
        commands.append((tokens, native_command))
        arguments = space.parameters.get(tokens, action_parameters(tokens[0], tokens[1:]))
        validate_parameters(tokens[0], tokens[1:], arguments)
        parameters.append(arguments)
    return ActionStructure(space.revision, tuple(_Node(tuple(sorted(items.items())), endings.get(i))
                                                for i, items in enumerate(edges)),
                           tuple(commands), space.terminal, parameters=tuple(parameters))
