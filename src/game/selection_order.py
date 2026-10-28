"""Public selection semantics; absence of evidence always preserves sequence order."""

from collections.abc import Mapping
from typing import Literal

from game.wire import ProtocolError

SELECTION_ORDER_SCHEMA = 'autospire-selection-order-v1'
SelectionOrder = Literal['unordered', 'ordered', 'unknown']


def selection_order(prompt: Mapping[str, object]) -> SelectionOrder:
    schema = prompt.get('selection_order_schema')
    value = prompt.get('selection_order')
    if 'selection_order_schema' not in prompt and 'selection_order' not in prompt:
        return 'unknown'
    if schema != SELECTION_ORDER_SCHEMA:
        raise ProtocolError('unsupported selection order schema')
    if value == 'unordered':
        return 'unordered'
    if value == 'ordered':
        return 'ordered'
    if value == 'unknown':
        return 'unknown'
    raise ProtocolError('invalid selection order')
