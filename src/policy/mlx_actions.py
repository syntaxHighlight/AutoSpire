"""Public complete-action semantics shared by Flow, history, Q and evaluation."""

from dataclasses import dataclass

from game.action_structure import ActionStructure
from game.observation import ProtocolError
from game.selection_order import SelectionOrder

ROLES = ('operation', 'source', 'target', 'stop', 'selected', 'tool', 'x', 'y', 'selection_mode')


@dataclass(frozen=True)
class ActionSemantics:
    operation: str
    references: tuple[str, ...]
    roles: tuple[str, ...]
    selection_order: SelectionOrder = 'unknown'
    cancelled: bool = False

    @property
    def unordered(self) -> bool:
        return self.operation == 'select_cards' and self.selection_order == 'unordered'

    @classmethod
    def from_action(cls, action: tuple[str, ...], structure: ActionStructure
                    ) -> 'ActionSemantics':
        if not action:
            raise ProtocolError('complete action requires an operation')
        structure.complete_command(structure.cursor(action), revision=structure.revision)
        if action[0] != 'select_cards':
            return cls(action[0], action[1:], ('source', 'target')[:len(action) - 1])
        if len(action) < 2 or action[-1] != 'finish':
            raise ProtocolError('selection requires a complete finish')
        selected = action[1:-1]
        order = structure.selection_order
        selected = structure.canonical_selected(selected)
        cancelled = not selected and structure.minimum > 0 and structure.cancelable
        return cls(action[0], selected, ('selected',) * len(selected), order, cancelled)
