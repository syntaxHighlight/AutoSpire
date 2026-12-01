"""Complete actions, legal token prefixes and revision-bound native routing."""

from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Literal

from .combat_action_ir import CombatMove, PickerCandidate
from .identity import canonical_json
from .json_types import JSONObject, JSONValue
from .publication import (
    Publication,
    as_object,
    as_rows,
    get,
    wire_fields,
    wire_index,
    wire_integer,
    wire_string,
)


class ActionContractError(ValueError):
    """An action declaration contradicts the published decision."""


class IncompleteActionDomain(ActionContractError):
    """The publication cannot express the full legal domain."""


OPERATIONS = frozenset({
    "use", "buy", "choose", "travel", "divine", "discard", "leave",
    "end_turn", "open_chest", "take_reward", "skip_reward",
})
ROLES = frozenset({"source", "target", "reward", "shop_entry", "choice_item", "selected_card", "argument_card"})
TOOLS = frozenset({"small", "big"})
SCOPES = frozenset({"room", "rewards"})


def _keys(value: JSONValue) -> tuple[str, ...] | None:
    if not isinstance(value, list):
        return None
    keys: list[str] = []
    for row in value:
        key = wire_string(row)
        if key is None:
            return None
        keys.append(key)
    return tuple(keys)


def _position(value: JSONValue) -> tuple[int, int] | None:
    row, col = wire_integer(get(value, "row")), wire_integer(get(value, "col"))
    if (wire_fields(value, "row", "col") and row is not None and col is not None
            and -(2**31) <= row < 2**31 and -(2**31) <= col < 2**31):
        return row, col
    return None


def _name_in(value: JSONValue, choices: frozenset[str]) -> str | None:
    return value if isinstance(value, str) and value in choices else None


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ActionContractError(message)


@dataclass(frozen=True, slots=True)
class ActionToken:
    kind: str
    operation: str | None = None
    role: str | None = None
    key: str | None = None
    row: int | None = None
    col: int | None = None
    x: int | None = None
    y: int | None = None
    tool: str | None = None
    scope: str | None = None

    @property
    def json(self) -> JSONObject:
        match self.kind:
            case "operation":
                return {"kind": self.kind, "operation": self.operation}
            case "object":
                return {"kind": self.kind, "role": self.role, "key": self.key}
            case "map_position":
                return {"kind": self.kind, "destination": {"row": self.row, "col": self.col}}
            case "divination_tool":
                return {"kind": self.kind, "tool": self.tool}
            case "crystal_cell":
                return {"kind": self.kind, "x": self.x, "y": self.y}
            case "leave_scope":
                return {"kind": self.kind, "scope": self.scope}
            case _:
                return {"kind": self.kind}

    @classmethod
    def from_json(cls, value: JSONValue) -> ActionToken:
        kind = get(value, "kind")
        match kind:
            case "operation" if wire_fields(value, "kind", "operation"):
                operation = _name_in(get(value, "operation"), OPERATIONS)
                if operation is not None:
                    return cls(kind, operation=operation)
            case "object" if wire_fields(value, "kind", "role", "key"):
                role = _name_in(get(value, "role"), ROLES)
                key = wire_string(get(value, "key"))
                if role is not None and key is not None:
                    return cls(kind, role=role, key=key)
            case "implicit_target" | "list_end" | "cancel" if wire_fields(value, "kind"):
                return cls(kind)
            case "map_position" if wire_fields(value, "kind", "destination"):
                point = _position(get(value, "destination"))
                if point is not None:
                    return cls(kind, row=point[0], col=point[1])
            case "divination_tool" if wire_fields(value, "kind", "tool"):
                tool = _name_in(get(value, "tool"), TOOLS)
                if tool is not None:
                    return cls(kind, tool=tool)
            case "crystal_cell" if wire_fields(value, "kind", "x", "y"):
                x, y = wire_index(get(value, "x")), wire_index(get(value, "y"))
                if x is not None and y is not None and x <= 10 and y <= 10:
                    return cls(kind, x=x, y=y)
            case "leave_scope" if wire_fields(value, "kind", "scope"):
                scope = _name_in(get(value, "scope"), SCOPES)
                if scope is not None:
                    return cls(kind, scope=scope)
        raise ActionContractError("malformed action token")


LIST_END = ActionToken("list_end")
CANCEL_TOKEN = ActionToken("cancel")


def _operation(operation: str) -> ActionToken:
    return ActionToken("operation", operation=operation)


def _object(role: str, key: str | None) -> ActionToken:
    return ActionToken("object", role=role, key=key)


@dataclass(frozen=True, slots=True)
class CompleteAction:
    operation: str
    source: str | None = None
    target: str | None = None
    shop_entry: str | None = None
    selected: tuple[str, ...] | None = None
    cards: tuple[str, ...] | None = None
    control: str | None = None
    row: int | None = None
    col: int | None = None
    x: int | None = None
    y: int | None = None
    tool: str | None = None
    scope: str | None = None
    reward: str | None = None

    @property
    def json(self) -> JSONObject:
        fields: JSONObject = {"operation": self.operation}
        match self.operation:
            case "use":
                fields.update(source=self.source, target=self.target)
            case "discard":
                fields["source"] = self.source
            case "buy":
                fields["shop_entry"] = self.shop_entry
            case "choose":
                fields["control"] = self.control
                if self.control == "submit" and self.selected is not None:
                    fields["selected"] = list(self.selected)
            case "travel":
                fields["destination"] = {"row": self.row, "col": self.col}
            case "divine":
                fields.update(tool=self.tool, x=self.x, y=self.y)
            case "take_reward" | "skip_reward":
                fields["reward"] = self.reward
            case "leave":
                fields["scope"] = self.scope
        if self.cards is not None:
            fields["cards"] = list(self.cards)
        return fields

    @classmethod
    def from_json(cls, value: JSONValue) -> CompleteAction:
        row = as_object(value)
        operation = get(value, "operation")
        if row is None or _name_in(operation, OPERATIONS) is None:
            raise ActionContractError("malformed complete action")
        cards = _keys(row["cards"]) if "cards" in row else None
        if "cards" in row and cards is None:
            raise ActionContractError("malformed card argument")
        card_keys = ("cards",) if cards is not None else ()
        match operation:
            case "use" if wire_fields(row, "operation", "source", "target"):
                source, target = wire_string(row["source"]), wire_string(row["target"])
                if source is not None and (target is not None or row["target"] is None):
                    return cls(operation, source=source, target=target)
            case "discard" if wire_fields(row, "operation", "source"):
                source = wire_string(row["source"])
                if source is not None:
                    return cls(operation, source=source)
            case "buy" if wire_fields(row, "operation", "shop_entry", *card_keys):
                entry = wire_string(row["shop_entry"])
                if entry is not None:
                    return cls(operation, shop_entry=entry, cards=cards)
            case "choose":
                if wire_fields(row, "operation", "control") and row["control"] == "cancel":
                    return cls(operation, control="cancel")
                if wire_fields(row, "operation", "control", "selected", *card_keys) and row["control"] == "submit":
                    selected = _keys(row["selected"])
                    if selected is not None and (cards is None or len(selected) == 1):
                        return cls(operation, control="submit", selected=selected, cards=cards)
            case "travel" if wire_fields(row, "operation", "destination"):
                point = _position(row["destination"])
                if point is not None:
                    return cls(operation, row=point[0], col=point[1])
            case "divine" if wire_fields(row, "operation", "tool", "x", "y"):
                tool = _name_in(row["tool"], TOOLS)
                x, y = wire_index(row["x"]), wire_index(row["y"])
                if tool is not None and x is not None and y is not None and x <= 10 and y <= 10:
                    return cls(operation, tool=tool, x=x, y=y)
            case "take_reward" | "skip_reward" if wire_fields(row, "operation", "reward"):
                reward = wire_string(row["reward"])
                if reward is not None:
                    return cls(operation, reward=reward)
            case "leave" if wire_fields(row, "operation", "scope"):
                scope = _name_in(row["scope"], SCOPES)
                if scope is not None:
                    return cls(operation, scope=scope)
            case "end_turn" | "open_chest" if wire_fields(row, "operation"):
                return cls(operation)
        raise ActionContractError("malformed complete action")

    def finite_tokens(self) -> tuple[ActionToken, ...]:
        start = _operation(self.operation)
        match self.operation:
            case "use":
                target = ActionToken("implicit_target") if self.target is None else _object("target", self.target)
                return start, _object("source", self.source), target
            case "discard":
                return start, _object("source", self.source)
            case "buy" if self.cards is None:
                return start, _object("shop_entry", self.shop_entry)
            case "choose" if self.cards is None and self.selected is not None and len(self.selected) == 1:
                return start, _object("choice_item", self.selected[0])
            case "travel":
                return start, ActionToken("map_position", row=self.row, col=self.col)
            case "divine":
                return start, ActionToken("divination_tool", tool=self.tool), ActionToken("crystal_cell", x=self.x, y=self.y)
            case "take_reward" | "skip_reward":
                return start, _object("reward", self.reward)
            case "leave":
                return start, ActionToken("leave_scope", scope=self.scope)
            case "end_turn" | "open_chest":
                return (start,)
            case _:
                return ()


CANCEL_ACTION = CompleteAction("choose", control="cancel")


@dataclass(frozen=True, slots=True)
class Composition:
    kind: str
    key: str | None = None

    @property
    def prefix(self) -> tuple[ActionToken, ...]:
        match self.kind:
            case "pending_cards":
                return (_operation("choose"),)
            case "purchase_cards":
                return _operation("buy"), _object("shop_entry", self.key)
            case "option_cards":
                return _operation("choose"), _object("choice_item", self.key)
        raise ActionContractError("unknown composition")

    @property
    def role(self) -> str:
        return "selected_card" if self.kind == "pending_cards" else "argument_card"

    @property
    def json(self) -> JSONObject:
        match self.kind:
            case "purchase_cards":
                return {"kind": self.kind, "shop_entry": self.key}
            case "option_cards":
                return {"kind": self.kind, "option": self.key}
            case _:
                return {"kind": self.kind}

    def complete(self, cards: tuple[str, ...]) -> CompleteAction:
        if self.kind == "pending_cards":
            return CompleteAction("choose", selected=cards, control="submit")
        if self.kind == "purchase_cards":
            return CompleteAction("buy", shop_entry=self.key, cards=cards)
        if self.key is None:
            raise ActionContractError("option composition requires a key")
        return CompleteAction("choose", selected=(self.key,), cards=cards, control="submit")

    def picks(self, action: CompleteAction) -> tuple[str, ...] | None:
        if self.kind == "pending_cards" and action.operation == "choose" and action.cards is None:
            return action.selected
        if self.kind == "purchase_cards" and action.operation == "buy" and action.shop_entry == self.key:
            return action.cards
        if self.kind == "option_cards" and action.operation == "choose" and action.selected == (self.key,):
            return action.cards
        return None


PENDING_CARDS = Composition("pending_cards")


@dataclass(frozen=True, slots=True)
class ActionRoot:
    action: CompleteAction | None = None
    composition: Composition | None = None

    @property
    def prefix(self) -> tuple[ActionToken, ...]:
        if self.action is not None:
            return self.action.finite_tokens()
        if self.composition is not None:
            return self.composition.prefix
        return ()


@dataclass(frozen=True, slots=True)
class ActionPrefix:
    kind: Literal["invalid", "complete", "branch"]
    tokens: tuple[ActionToken, ...] = ()
    action: CompleteAction | None = None


_INVALID = ActionPrefix("invalid")


@dataclass(slots=True)
class _SelectionState:
    selected: list[int] = field(default_factory=list)
    used: set[int] = field(default_factory=set)
    used_at_last_rank: int = 0

    @property
    def last(self) -> int:
        return self.selected[-1] if self.selected else -1


def _utf16(value: str) -> bytes:
    return value.encode("utf-16-be")


def _is_card_definition(value: str) -> bool:
    return value.startswith("CARD.") and bool(value[5:]) and all(
        char in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_" for char in value[5:]
    )


@dataclass(frozen=True, slots=True, init=False)
class CardSelection:
    candidates: tuple[str, ...]
    minimum: int
    maximum: int
    ordered: bool
    cancelable: bool
    indices: Mapping[str, int] = field(repr=False)
    _ranks: tuple[int, ...] | None = field(repr=False)
    _eligible_counts: tuple[int, ...] = field(repr=False)

    def __init__(
        self, candidates: Sequence[str], minimum: int, maximum: int, ordered: bool,
        cancelable: bool = False, definitions: Mapping[str, str] | None = None,
    ) -> None:
        _require(0 <= minimum <= maximum <= len(candidates) and (not ordered or maximum > 1),
                 "invalid card selection bounds or order")
        candidates = tuple(candidates)
        indices = {key: index for index, key in enumerate(candidates)}
        _require(len(indices) == len(candidates) and all(candidates),
                 "card candidates must have distinct nonempty references")
        ranks: tuple[int, ...] | None = None
        eligible: list[int] = []
        if definitions is not None:
            names = tuple(definitions.get(key, "") for key in candidates)
            _require(ordered and all(map(_is_card_definition, names)),
                     "definition order requires known deck card definitions")
            sorted_names = sorted(set(names), key=_utf16)
            index_by_name = {name: index for index, name in enumerate(sorted_names)}
            ranks = tuple(index_by_name[name] for name in names)
            eligible = [0] * len(sorted_names)
            for rank in ranks:
                eligible[rank] += 1
            for rank in range(len(eligible) - 2, -1, -1):
                eligible[rank] += eligible[rank + 1]

        object.__setattr__(self, "candidates", candidates)
        object.__setattr__(self, "minimum", minimum)
        object.__setattr__(self, "maximum", maximum)
        object.__setattr__(self, "ordered", ordered)
        object.__setattr__(self, "cancelable", cancelable)
        object.__setattr__(self, "indices", indices)
        object.__setattr__(self, "_ranks", ranks)
        object.__setattr__(self, "_eligible_counts", tuple(eligible))

    def _can_select(self, index: int, state: _SelectionState) -> bool:
        count = len(state.selected)
        if count >= self.maximum:
            return False
        if not self.ordered:
            return index > state.last and count + len(self.candidates) - index >= self.minimum
        if index in state.used:
            return False
        ranks = self._ranks
        if ranks is None:
            return True
        last_rank = ranks[state.last] if state.last != -1 else -1
        rank = ranks[index]
        used = state.used_at_last_rank if rank == last_rank else 0
        return rank >= last_rank and count + self._eligible_counts[rank] - used >= self.minimum

    def _append(self, key: str | None, state: _SelectionState) -> bool:
        index = self.indices.get(key) if key is not None else None
        if index is None or not self._can_select(index, state):
            return False
        if self.ordered:
            state.used.add(index)
        ranks = self._ranks
        if ranks is not None:
            state.used_at_last_rank = (state.used_at_last_rank + 1
                                       if state.last != -1 and ranks[state.last] == ranks[index] else 1)
        state.selected.append(index)
        return True

    def indices_for(self, picks: Sequence[str]) -> tuple[int, ...] | None:
        if not self.minimum <= len(picks) <= self.maximum:
            return None
        state = _SelectionState()
        if not all(self._append(key, state) for key in picks):
            return None
        return tuple(state.selected)

    @property
    def definition_order(self) -> tuple[tuple[int, ...], tuple[int, ...]] | None:
        """Return candidate ranks and the count at or above each rank."""
        if self._ranks is None:
            return None
        return self._ranks, self._eligible_counts

    def forced_completion(self, composition: Composition) -> CompleteAction | None:
        if self.cancelable or self.minimum != self.maximum:
            return None
        if self.maximum == 0:
            return composition.complete(())
        if self.maximum != len(self.candidates):
            return None
        if not self.ordered:
            return composition.complete(self.candidates)
        # An ordered all-card selection is unique only when normalization
        # fixes every position. Cards with equal definitions may swap.
        ranks = self._ranks
        if ranks is None or len(set(ranks)) != len(ranks):
            return None
        return composition.complete(tuple(key for _, key in sorted(zip(ranks, self.candidates, strict=True))))

    def inspect(self, suffix: Sequence[ActionToken], composition: Composition) -> ActionPrefix:
        state = _SelectionState()
        for offset, token in enumerate(suffix):
            if token == CANCEL_TOKEN and composition == PENDING_CARDS and self.cancelable and len(suffix) == 1:
                return ActionPrefix("complete", action=CANCEL_ACTION)
            if token == LIST_END and offset == len(suffix) - 1 and len(state.selected) >= self.minimum:
                action = composition.complete(tuple(self.candidates[index] for index in state.selected))
                return ActionPrefix("complete", action=action)
            if token.kind != "object" or token.role != composition.role or not self._append(token.key, state):
                return _INVALID
        tokens: list[ActionToken] = []
        if not state.selected and self.cancelable:
            tokens.append(CANCEL_TOKEN)
        if len(state.selected) >= self.minimum:
            tokens.append(LIST_END)
        if len(state.selected) < self.maximum:
            start = 0 if self.ordered else state.last + 1
            tokens.extend(_object(composition.role, self.candidates[index])
                          for index in range(start, len(self.candidates)) if self._can_select(index, state))
        return ActionPrefix("branch", tuple(tokens)) if tokens else _INVALID


@dataclass(slots=True)
class _Node:
    edges: dict[ActionToken, _Node] = field(default_factory=dict)
    action: CompleteAction | None = None
    composition: Composition | None = None


class ActionSpace:
    def __init__(self, roots: Sequence[ActionRoot], selections: Mapping[Composition, CardSelection] | None = None) -> None:
        if not roots:
            raise IncompleteActionDomain("empty active domain")
        self.roots = tuple(roots)
        self._root_set = frozenset(self.roots)
        self._selections = dict(selections or {})
        self._finite: set[CompleteAction] = set()
        self._trie = _Node()
        compositions: set[Composition] = set()
        for root in self.roots:
            _require((root.action is None) != (root.composition is None), "root must have exactly one action kind")
            prefix = root.prefix
            _require(bool(prefix), "invalid action parameter or fixed prefix")
            for token in prefix:
                _require(_valid_fixed_token(token), "invalid action parameter or fixed prefix")
            node = self._trie
            for token in prefix:
                _require(node.action is None, "complete action has a legal extension")
                next_node = node.edges.get(token)
                if next_node is None:
                    next_node = _Node()
                    node.edges[token] = next_node
                node = next_node
            action, composition = root.action, root.composition
            if action is not None:
                _require(action not in self._finite, "duplicate complete action")
                _require(not node.edges and node.composition is None, "complete action has a legal extension")
                node.action = action
                self._finite.add(action)
            elif composition is not None:
                selection = self._selections.get(composition)
                _require(composition not in compositions and selection is not None and node.action is None
                         and (not selection.cancelable or composition == PENDING_CARDS),
                         "duplicate or invalid card argument rule")
                node.composition = composition
                compositions.add(composition)
        _require(compositions == self._selections.keys(), "selection contract without matching root")
        pending = self._selections.get(PENDING_CARDS)
        if pending is not None and pending.minimum <= 1 <= pending.maximum:
            _require(not any(action.operation == "choose" and action.selected and action.selected[0] in pending.indices
                             for action in self._finite), "finite choice duplicates a pending singleton")
        self.forced_action = self._forced_action()
        self.has_choice = self.forced_action is None

    def _forced_action(self) -> CompleteAction | None:
        if len(self.roots) != 1:
            return None
        root = self.roots[0]
        if root.composition is None:
            return root.action
        return self._selections[root.composition].forced_completion(root.composition)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, ActionSpace) and self.roots == other.roots and self._selections == other._selections

    @property
    def json(self) -> JSONObject:
        rules: list[JSONValue] = []
        finite: list[JSONValue] = []
        for root in self.roots:
            if root.action is not None:
                finite.append(root.action.json)
            elif root.composition is not None:
                if finite:
                    rules.append({"kind": "finite", "legal": finite})
                    finite = []
                rules.append(root.composition.json)
        if finite:
            rules.append({"kind": "finite", "legal": finite})
        return {"kind": "active", "rules": rules}

    def inspect(self, prefix: Sequence[ActionToken], root: ActionRoot | None = None) -> ActionPrefix:
        if root is not None:
            if root not in self._root_set:
                return _INVALID
            supplied, fixed = tuple(prefix), root.prefix
            if len(supplied) < len(fixed):
                return ActionPrefix("branch", (fixed[len(supplied)],)) if fixed[:len(supplied)] == supplied else _INVALID
            if supplied[:len(fixed)] != fixed:
                return _INVALID
            if root.action is not None:
                return ActionPrefix("complete", action=root.action) if supplied == fixed else _INVALID
            if root.composition is None:
                return _INVALID
            return self._selections[root.composition].inspect(supplied[len(fixed):], root.composition)
        node = self._trie
        for index, token in enumerate(prefix):
            next_node = node.edges.get(token)
            if next_node is not None:
                node = next_node
            elif node.composition is not None:
                return self._selections[node.composition].inspect(prefix[index:], node.composition)
            else:
                return _INVALID
        if node.action is not None:
            return ActionPrefix("complete", action=node.action)
        tokens = tuple(node.edges)
        if node.composition is not None:
            continuation = self._selections[node.composition].inspect((), node.composition)
            if continuation.kind == "branch":
                tokens += continuation.tokens
        return ActionPrefix("branch", tokens) if tokens else _INVALID

    def completed_composition(self, action: CompleteAction) -> tuple[Composition, tuple[int, ...]] | None:
        if action.operation == "buy" and action.cards is not None:
            composition = Composition("purchase_cards", action.shop_entry)
        elif action.operation == "choose" and action.cards is not None:
            if action.selected is None or len(action.selected) != 1:
                return None
            composition = Composition("option_cards", action.selected[0])
        elif action.operation == "choose":
            composition = PENDING_CARDS
        else:
            return None
        selection = self._selections.get(composition)
        if selection is None:
            return None
        if action == CANCEL_ACTION:
            return (composition, ()) if selection.cancelable else None
        picks = composition.picks(action)
        if picks is None or composition.complete(picks) != action:
            return None
        indices = selection.indices_for(picks)
        return (composition, indices) if indices is not None else None

    def root_for(self, action: CompleteAction) -> ActionRoot | None:
        if action in self._finite:
            return ActionRoot(action=action)
        matched = self.completed_composition(action)
        return ActionRoot(composition=matched[0]) if matched is not None else None

    def root_and_tokens_for(self, action: CompleteAction) -> tuple[ActionRoot, tuple[ActionToken, ...]] | None:
        """Bind a legal action and build its canonical sequence from the same lookup."""
        if action in self._finite:
            root = ActionRoot(action=action)
            return root, root.prefix
        matched = self.completed_composition(action)
        if matched is None:
            return None
        composition, indices = matched
        root = ActionRoot(composition=composition)
        if action == CANCEL_ACTION:
            return root, root.prefix + (CANCEL_TOKEN,)
        candidates = self._selections[composition].candidates
        return root, root.prefix + tuple(_object(composition.role, candidates[index]) for index in indices) + (LIST_END,)

    def tokens_for(self, action: CompleteAction) -> tuple[ActionToken, ...] | None:
        matched = self.root_and_tokens_for(action)
        return matched[1] if matched is not None else None

    def is_ordered(self, root: ActionRoot) -> bool:
        selection = self._selections.get(root.composition) if root.composition is not None else None
        return selection is not None and selection.ordered

    def maximum_selection_count(self, root: ActionRoot) -> int | None:
        selection = self._selections.get(root.composition) if root.composition is not None else None
        return selection.maximum if selection is not None else None

    def card_selection(self, composition: Composition) -> CardSelection:
        return self._selections[composition]

    @classmethod
    def from_json(cls, actions: JSONValue, observation: JSONObject) -> ActionSpace:
        return _decode_space(actions, observation)


@lru_cache(maxsize=1024)
def _valid_fixed_token(token: ActionToken) -> bool:
    try:
        return ActionToken.from_json(token.json) == token
    except ActionContractError:
        return False


def _decode_space(actions: JSONValue, observation: JSONObject) -> ActionSpace:
    rules = as_rows(get(actions, "rules"))
    scene = as_object(observation.get("scene"))
    if get(actions, "kind") != "active" or not rules or scene is None:
        raise ActionContractError("expected active rules and a current observation")
    scene_type = scene.get("type")
    roots: list[ActionRoot] = []
    selections: dict[Composition, CardSelection] = {}
    entries: dict[str, JSONValue] | None = None

    def read_entries() -> dict[str, JSONValue]:
        nonlocal entries
        if entries is not None:
            return entries
        raw = scene.get("entries")
        rows = as_rows(get(raw, "value"))
        if get(raw, "state") != "known" or rows is None:
            raise ActionContractError("parameterized rules require known scene entries")
        entries = _index_rows(rows, "key", "scene entries")
        return entries

    for rule in rules:
        kind = get(rule, "kind")
        if kind == "finite":
            legal = as_rows(get(rule, "legal"))
            if not wire_fields(rule, "kind", "legal") or not legal:
                raise ActionContractError("empty or malformed finite rule")
            for raw in legal:
                action = CompleteAction.from_json(raw)
                key: str | None = None
                if scene_type == "shop" and action.operation == "buy" and action.cards is None:
                    key = action.shop_entry
                if (scene_type == "rest" and action.operation == "choose" and action.cards is None
                        and action.selected is not None and len(action.selected) == 1):
                    key = action.selected[0]
                if key is not None and get(scene.get("entries"), "state") == "known":
                    entry = as_object(read_entries().get(key))
                    if entry is not None and "card_argument" in entry:
                        _require(get(entry["card_argument"], "submission") == "open_selection",
                                 "folded card argument requires a parameterized action")
                roots.append(ActionRoot(action=action))
            continue
        if kind == "pending_cards":
            _require(wire_fields(rule, "kind") and scene_type == "card_select" and "selection" in scene,
                     "pending_cards requires a card selection scene")
            composition, contract = PENDING_CARDS, scene["selection"]
        elif kind in ("purchase_cards", "option_cards"):
            purchase = kind == "purchase_cards"
            field = "shop_entry" if purchase else "option"
            key = wire_string(get(rule, field))
            if not wire_fields(rule, "kind", field) or scene_type != ("shop" if purchase else "rest") or key is None:
                raise ActionContractError("invalid parameterized action rule")
            entry = as_object(read_entries().get(key))
            expected = "removal_service" if purchase else "rest_option"
            if (entry is None or entry.get("kind") != expected or "card_argument" not in entry
                    or get(entry.get("enabled"), "state") != "known"
                    or get(entry.get("enabled"), "value") is not True
                    or not purchase and entry.get("option_kind") not in ("SMITH", "COOK")):
                raise ActionContractError("parameterized action requires an enabled parent entry")
            composition, contract = Composition(kind, key), entry["card_argument"]
        else:
            raise ActionContractError("unknown action rule")
        _require(composition not in selections, "duplicate card selection rule")
        selections[composition] = _normalized_selection(contract, composition, observation)
        roots.append(ActionRoot(composition=composition))
    return ActionSpace(roots, selections)


def _normalized_selection(contract: JSONValue, composition: Composition, observation: JSONObject) -> CardSelection:
    row = as_object(contract)
    if row is None:
        raise ActionContractError("malformed card selection contract")
    pending = composition == PENDING_CARDS
    candidates = as_rows(row.get("candidates"))
    minimum = wire_index(row.get("minimum"))
    requested = wire_index(row.get("maximum"))
    order = row.get("order")
    if candidates is None or minimum is None or requested is None or order not in ("ordered", "unordered") or row.get("allow_repeated") is not False:
        raise ActionContractError("malformed card selection contract")
    maximum = min(requested, len(candidates))
    if pending and (maximum != requested or not isinstance(row.get("cancelable"), bool)):
        raise ActionContractError("invalid pending card selection bounds")
    if not pending and "submission" in row:
        raise ActionContractError("separate card picker requires a finite opening action")
    normalize = "submission_order_normalization" in row
    if normalize:
        _require(pending and order == "ordered" and row["submission_order_normalization"] == "definition_ordinal_v1"
                 and all(get(candidate, "kind") == "reference" for candidate in candidates),
                 "definition order requires an ordered pending deck selection")
    keys: list[str] = []
    for candidate in candidates:
        if not pending:
            key = wire_string(candidate)
        elif get(candidate, "kind") == "reference":
            key = wire_string(get(candidate, "key"))
        elif get(candidate, "kind") == "inline" and get(get(candidate, "card"), "zone") == "offer":
            key = wire_string(get(get(candidate, "card"), "key"))
        else:
            key = None
        if key is None:
            raise ActionContractError("invalid public selection candidate")
        keys.append(key)
    definitions = _deck_definitions(observation, set(keys)) if normalize else None
    return CardSelection(keys, minimum, maximum, order == "ordered", pending and row.get("cancelable") is True, definitions)


def _deck_definitions(observation: JSONObject, candidates: set[str]) -> dict[str, str]:
    deck = get(observation.get("player"), "deck")
    wrapped = get(deck, "value")
    refs = as_rows(observation.get("card_refs"))
    groups = as_rows(get(get(wrapped, "value"), "groups"))
    if get(deck, "state") != "known" or get(wrapped, "kind") != "inline" or refs is None or groups is None:
        raise ActionContractError("definition order requires an expanded public deck")
    definitions: dict[str, str] = {}
    for ref in refs:
        key, group = wire_string(get(ref, "key")), wire_index(get(ref, "group"))
        if key is None or key not in candidates:
            continue
        if get(ref, "zone") != "deck" or group is None or group >= len(groups):
            raise ActionContractError("definition order requires a known deck card group")
        definition = get(get(groups[group], "description"), "definition")
        identity = wire_string(get(definition, "value"))
        if get(definition, "state") != "known" or identity is None or not _is_card_definition(identity) or key in definitions:
            raise ActionContractError("definition order requires exactly one known deck definition per candidate")
        definitions[key] = identity
    _require(definitions.keys() == candidates, "definition-normalized candidate missing a public deck reference")
    return definitions


def _index_rows[Row: JSONValue | Mapping[str, JSONValue]](
    rows: Iterable[Row], field: str, context: str,
) -> dict[str, Row]:
    indexed: dict[str, Row] = {}
    for row in rows:
        key = wire_string(get(row, field))
        if key is None or key in indexed:
            raise ActionContractError(f"{context} must have unique instance references")
        indexed[key] = row
    return indexed


class ActionCodec:
    version = "action-prefix-v1"

    def __init__(
        self, space: ActionSpace, *, run_id: str, revision: int, catalog_id: str, publication_id: str,
    ) -> None:
        _require(bool(run_id and catalog_id and publication_id) and 0 <= revision < 2**53,
                 "expected an active decision and its publication identity")
        self.space = space
        self._run_id = run_id
        self._revision = revision
        self._catalog_id = catalog_id
        self._publication_id = publication_id

    def encode(self, action: CompleteAction) -> JSONObject | None:
        tokens = self.space.tokens_for(action)
        if tokens is None:
            return None
        return {
            "codec": self.version, "decision": {"run_id": self._run_id, "revision": self._revision},
            "catalog_id": self._catalog_id, "publication_id": self._publication_id,
            "tokens": [token.json for token in tokens],
        }

    def decode(self, envelope: JSONValue) -> CompleteAction | None:
        tokens = as_rows(get(envelope, "tokens"))
        actual = get(envelope, "decision")
        if (tokens is None or not wire_fields(envelope, "codec", "decision", "catalog_id", "publication_id", "tokens")
                or not wire_fields(actual, "run_id", "revision") or wire_integer(get(actual, "revision")) != self._revision
                or get(actual, "run_id") != self._run_id or get(envelope, "codec") != self.version
                or get(envelope, "catalog_id") != self._catalog_id or get(envelope, "publication_id") != self._publication_id):
            return None
        try:
            prefix = tuple(ActionToken.from_json(token) for token in tokens)
        except ActionContractError:
            return None
        return self.space.inspect(prefix).action


@dataclass(frozen=True, slots=True)
class _SelectionRoute:
    selection: CardSelection
    action: str
    arguments: JSONObject
    wire_positions: tuple[int, ...] | None = None

    def command(self, indices: tuple[int, ...]) -> JSONObject:
        native = [self.wire_positions[index] for index in indices] if self.wire_positions is not None else list(indices)
        if self.wire_positions is not None and not self.selection.ordered:
            native.sort()
        return {"cmd": "action", "action": self.action,
                "args": {**self.arguments, "indices": ",".join(map(str, native))}}


@dataclass(frozen=True, slots=True)
class BoundActions:
    revision: str
    space: ActionSpace | None
    scene: JSONObject
    selection_candidates: tuple[PickerCandidate, ...] = ()
    _finite_routes: Mapping[CompleteAction, JSONObject | CombatMove] = field(default_factory=dict, repr=False)
    _selection_routes: Mapping[Composition, _SelectionRoute] = field(default_factory=dict, repr=False)

    @property
    def selection_rows(self) -> list[JSONValue]:
        return [{"ref": candidate.ref, "index": candidate.index} for candidate in self.selection_candidates]

    @property
    def actions(self) -> JSONObject:
        return self.space.json if self.space is not None else {"kind": "terminal"}

    @classmethod
    def bind(cls, publication: Publication) -> BoundActions:
        return _NativeBinder(publication).bind()

    def route(self, action: CompleteAction, expected_revision: str) -> JSONObject | None:
        if expected_revision != self.revision:
            return None
        direct = self._finite_routes.get(action)
        if isinstance(direct, CombatMove):
            return direct.command()
        if direct is not None or self.space is None:
            return direct
        completed = self.space.completed_composition(action)
        if completed is None:
            return None
        composition, indices = completed
        route = self._selection_routes.get(composition)
        return route.command(indices) if route is not None else None


@dataclass(frozen=True, slots=True)
class _ParentArgument:
    selection: CardSelection | None
    opens_selector: bool


@dataclass(frozen=True, slots=True)
class _NativeAction:
    command: JSONObject
    name: str
    args: JSONObject
    parameters: list[JSONValue]

    @classmethod
    def parse(cls, row: JSONValue) -> _NativeAction:
        command = as_object(get(row, "command"))
        parameters = as_rows(get(row, "parameters"))
        name = wire_string(get(command, "action"))
        args = as_object(get(command, "args"))
        if (not wire_fields(row, "command", "parameters") or command is None or parameters is None
                or not wire_fields(command, "cmd", "action", "args") or command["cmd"] != "action"
                or name is None or args is None):
            raise ActionContractError("malformed native action row")
        return cls(command, name, args, parameters)

    def require_arguments(self, count: int, *names: str) -> None:
        _require(len(self.parameters) == count and self.args.keys() == set(names)
                 and all(wire_index(self.args[name]) is not None for name in names),
                 f"{self.name} has unexpected arguments or roles")

    def argument(self, index: int, role: str, field: str) -> JSONValue:
        if index >= len(self.parameters):
            raise ActionContractError(f"{self.name} missing {role} {field}")
        parameter = as_object(self.parameters[index])
        if parameter is None or not wire_fields(parameter, "role", field) or parameter["role"] != role:
            raise ActionContractError(f"{self.name} requires a {role} {field}")
        return parameter[field]

    def reference(self, index: int, role: str) -> str:
        ref = wire_string(self.argument(index, role, "ref"))
        if ref is None:
            raise ActionContractError(f"{self.name} requires a {role} reference")
        return ref

    def index(self, name: str) -> int:
        index = wire_index(self.args.get(name))
        if index is None:
            raise ActionContractError(f"{self.name} requires a {name} index")
        return index


_PICKERS = frozenset({"card_select", "card_reward", "bundle_select"})
_SUPPORTED = _PICKERS | {"combat", "map", "event", "crystal", "shop", "rest", "rewards", "treasure"}

_PROMPT_CHOICES = {
    "select_card_reward": ("card_reward", "candidates", "reward_card", "card_index"),
    "select_reward_alternative": ("card_reward", "alternatives", "reward_alternative", "alternative_index"),
    "select_bundle": ("bundle_select", "candidates", "bundle", "bundle_index"),
}
_SHOP_ARGUMENTS = {"buy_card": "card_index", "buy_relic": "relic_index", "buy_potion": "potion_index", "remove_card": None}


class _NativeBinder:
    def __init__(self, publication: Publication) -> None:
        self.publication = publication
        self.typed = publication.typed_decision
        self.frame = publication.frame
        self.ext = publication.extensions
        self.prompt = publication.prompt_header
        self.stage = self.frame.get("treasure_stage")
        self.type = {
            "combat_play": "combat", "map_select": "map", "event_choice": "event",
            "rest_site": "rest", "reward_screen": "rewards", "game_over": "terminal",
        }.get(publication.phase, publication.phase)
        if self.type == "event" and self.frame.get("minigame") == "crystal_sphere":
            self.type = "crystal"
        self._indices: dict[str, dict[str, Mapping[str, JSONValue]]] = {}
        self._parent_arguments: dict[str, _ParentArgument] = {}
        self._choices: set[str] = set()
        self._claims: set[str] = set()
        self._drops: set[str] = set()

    def bind(self) -> BoundActions:
        scene: JSONObject = {"type": self.type}
        if self.publication.is_terminal:
            _require(not self.publication.legal_actions and "prompt" not in self.ext, "terminal publication has actions")
            return BoundActions(self.publication.revision, None, scene)
        if self.type not in _SUPPORTED:
            raise IncompleteActionDomain(f"unsupported CLI phase {self.publication.phase}")
        if self.type == "crystal":
            context = self.frame.get("crystal_context")
            _require(wire_integer(get(context, "grid_width")) == 11 and wire_integer(get(context, "grid_height")) == 11,
                     "missing 11×11 crystal grid")
        if self.type == "treasure":
            _require(self.stage in ("unopened", "revealed"), "missing treasure stage")
        if self.type in _PICKERS:
            if get(self.prompt, "kind") != self.type:
                raise IncompleteActionDomain(f"missing CLI {self.type} prompt")
        else:
            _require("prompt" not in self.ext, "selection prompt disagrees with its phase")
        if self.type in ("shop", "rest"):
            entries = self._bind_parent_arguments()
            if entries:
                scene["entries"] = _known(entries)

        roots: list[ActionRoot] = []
        finite: dict[CompleteAction, JSONObject | CombatMove] = {}
        selections: dict[Composition, _SelectionRoute] = {}
        commands: set[bytes] = set()
        domain = self.publication.combat_domain
        if domain is not None:
            for move in domain.moves:
                if move.name == "end_turn":
                    action = CompleteAction("end_turn")
                elif move.name == "discard_potion":
                    action = CompleteAction("discard", source=move.source)
                else:
                    action = CompleteAction("use", source=move.source, target=move.target)
                _require(action not in finite, "duplicate complete action")
                finite[action] = move
                roots.append(ActionRoot(action=action))
        else:
            for raw in self.publication.legal_actions:
                row = _NativeAction.parse(raw)
                root = self._normalize(row)
                identity = canonical_json(row.command)
                _require(identity not in commands, "duplicate native command")
                commands.add(identity)
                if root.action is not None:
                    _require(root.action not in finite, "duplicate complete action")
                    finite[root.action] = row.command
                elif root.composition is not None:
                    composition = root.composition
                    parent = self._parent_arguments.get(composition.key) if composition.key is not None else None
                    if parent is None or parent.selection is None or composition in selections:
                        raise ActionContractError(f"missing or duplicate composition {composition.key}")
                    selections[composition] = _SelectionRoute(parent.selection, row.name, row.args)
                roots.append(root)
        self._validate_coverage(len(roots))

        selection_rows: tuple[PickerCandidate, ...] = ()
        if self.type == "card_select":
            selection, selection_rows, route = self._bind_pending()
            scene["selection"] = selection
            roots.append(ActionRoot(composition=PENDING_CARDS))
            selections[PENDING_CARDS] = route
        space = ActionSpace(roots, {composition: route.selection for composition, route in selections.items()})
        return BoundActions(self.publication.revision, space, scene, selection_rows, finite, selections)

    def _rows(self, group: str) -> Iterator[Mapping[str, JSONValue]]:
        if self.typed is not None and group != "crystal_cells":
            published = self.typed.action_rows(group)
            if published is None:
                raise ActionContractError(f"{group} is missing")
            yield from published
            return
        if group == "crystal_cells":
            raw = self.frame.get(group)
        elif group in ("candidates", "alternatives"):
            raw = get(self.prompt, group)
        else:
            raw = self.ext.get(group)
        rows = as_rows(raw)
        if rows is None:
            raise ActionContractError(f"{group} is missing")
        for row in rows:
            if not isinstance(row, dict):
                raise ActionContractError(f"{group} must have unique instance references")
            yield row

    def _lookup(self, group: str) -> dict[str, Mapping[str, JSONValue]]:
        indexed = self._indices.get(group)
        if indexed is None:
            indexed = _index_rows(self._rows(group), "ref", group)
            self._indices[group] = indexed
        return indexed

    def _match(self, group: str, ref: str, position: int, role: str) -> Mapping[str, JSONValue]:
        row = self._lookup(group).get(ref)
        if row is None or wire_index(get(row, "index")) != position:
            raise ActionContractError(f"{role} reference and index disagree")
        return row

    def _normalize(self, row: _NativeAction) -> ActionRoot:
        action: CompleteAction
        match row.name:
            case "play_card" | "use_potion" | "discard_potion":
                action = self._bind_use(row)
            case "end_turn":
                _require(self.type == "combat", "end_turn outside combat")
                row.require_arguments(0)
                action = CompleteAction("end_turn")
            case "select_map_node":
                _require(self.type == "map", "travel outside a map decision")
                row.require_arguments(1, "row", "col")
                point = self._lookup("map").get(row.reference(0, "map_node"))
                rank, col = row.index("row"), row.index("col")
                _require(wire_index(get(point, "row")) == rank and wire_index(get(point, "col")) == col,
                         "map reference disagrees with the joint destination")
                action = CompleteAction("travel", row=rank, col=col)
            case "choose_option":
                return self._bind_choice(row)
            case "buy_card" | "buy_relic" | "buy_potion" | "remove_card":
                return self._bind_buy(row)
            case "leave_room":
                _require(self.type in ("shop", "rest"), "leave_room outside its phase")
                row.require_arguments(1)
                ref = row.reference(0, "choice")
                _require_choice(self._lookup("choices").get(ref), row, None)
                self._choices.add(ref)
                action = CompleteAction("leave", scope="room")
            case "leave_rewards":
                _require(self.type == "rewards", "leave_rewards outside a reward screen")
                row.require_arguments(0)
                action = CompleteAction("leave", scope="rewards")
            case "open_chest":
                _require(self.type == "treasure" and self.stage == "unopened", "open_chest without an unopened chest")
                row.require_arguments(0)
                action = CompleteAction("open_chest")
            case "take_reward" | "skip_reward":
                _require(self.type == "rewards" or self.type == "treasure" and self.stage == "revealed",
                         f"{row.name} outside a revealed reward phase")
                row.require_arguments(1, "reward_index")
                ref = row.reference(0, "reward")
                entry = self._match("rewards", ref, row.index("reward_index"), "reward")
                if row.name == "take_reward":
                    _require(get(entry, "enabled") is True, "take_reward refers to a disabled reward")
                    self._claims.add(ref)
                else:
                    self._drops.add(ref)
                action = CompleteAction(row.name, reward=ref)
            case "select_card_reward" | "select_reward_alternative" | "select_bundle":
                scene, group, role, key = _PROMPT_CHOICES[row.name]
                _require(self.type == scene, f"{row.name} outside its pending choice phase")
                row.require_arguments(1, key)
                ref = row.reference(0, role)
                self._match(group, ref, row.index(key), role)
                self._choices.add(ref)
                action = CompleteAction("choose", selected=(ref,), control="submit")
            case _:
                raise IncompleteActionDomain(f"unsupported CLI action {row.name}")
        return ActionRoot(action=action)

    def _bind_use(self, row: _NativeAction) -> CompleteAction:
        potion = row.name != "play_card"
        _require(potion or self.type == "combat", "play_card outside combat")
        combat_picker = self.type in _PICKERS and (
            (self.typed.has_row_collection("enemies") if self.typed is not None else as_rows(self.ext.get("enemies")) is not None)
            or "combat_pile_inspection" in self.ext
        )
        _require(not potion or not combat_picker, "pending combat choice cannot settle a potion")
        source_index = "potion_index" if potion else "card_index"
        targeted = "target_index" in row.args
        _require(not targeted or self.type == "combat" and row.name != "discard_potion",
                 f"{row.name} cannot have a target here")
        if targeted:
            row.require_arguments(2, source_index, "target_index")
        else:
            row.require_arguments(1, source_index)
        source = row.reference(0, "source")
        record = self._match("potions" if potion else "cards", source, row.index(source_index), "source")
        _require(potion or get(record, "zone") == "hand", "card action does not refer to the current hand")
        if row.name == "discard_potion":
            return CompleteAction("discard", source=source)
        if not targeted:
            return CompleteAction("use", source=source)
        target = row.reference(1, "target")
        self._match("enemies", target, row.index("target_index"), "target")
        return CompleteAction("use", source=source, target=target)

    def _bind_choice(self, row: _NativeAction) -> ActionRoot:
        _require(self.type in ("event", "rest", "crystal"), "choose_option outside its phase")
        row.require_arguments(4 if self.type == "crystal" else 1, "option_index")
        ref = row.reference(0, "choice")
        choice = self._match("choices", ref, row.index("option_index"), "choice")
        _require_choice(choice, row, "option_index")
        self._choices.add(ref)
        if self.type == "crystal":
            return ActionRoot(action=self._bind_crystal(row, choice))
        if self.type == "rest" and _deck_option(choice):
            argument = self._parent_arguments.get(ref)
            if argument is None:
                raise IncompleteActionDomain(f"unpublished_card_argument for {ref}")
            if not argument.opens_selector:
                return ActionRoot(composition=Composition("option_cards", ref))
        return ActionRoot(action=CompleteAction("choose", selected=(ref,), control="submit"))

    def _bind_crystal(self, row: _NativeAction, choice: Mapping[str, JSONValue]) -> CompleteAction:
        tool = _name_in(row.argument(1, "tool", "value"), TOOLS)
        x, y = wire_index(row.argument(2, "x", "value")), wire_index(row.argument(3, "y", "value"))
        ref = wire_string(get(choice, "cell_ref"))
        if (tool is None or x is None or y is None or x > 10 or y > 10 or ref is None
                or get(choice, "tool") != tool
                or row.index("option_index") != 2 * (y * 11 + x) + (0 if tool == "small" else 1)):
            raise ActionContractError("crystal action, original cell, and native option disagree")
        columns = self.publication.crystal_columns
        if columns is not None:
            matches = columns.matches_hidden(ref, x, y)
        else:
            cell = self._lookup("crystal_cells").get(ref)
            matches = (wire_index(get(cell, "x")) == x and wire_index(get(cell, "y")) == y
                       and get(cell, "hidden") is True)
        if not matches:
            raise ActionContractError("crystal action, original cell, and native option disagree")
        return CompleteAction("divine", tool=tool, x=x, y=y)

    def _bind_buy(self, row: _NativeAction) -> ActionRoot:
        _require(self.type == "shop", f"{row.name} outside a shop decision")
        argument_name = _SHOP_ARGUMENTS[row.name]
        row.require_arguments(1, *((argument_name,) if argument_name is not None else ()))
        ref = row.reference(0, "shop_entry")
        _require_choice(self._lookup("choices").get(ref), row, argument_name)
        self._choices.add(ref)
        if row.name == "remove_card":
            argument = self._parent_arguments.get(ref)
            if argument is None:
                raise IncompleteActionDomain(f"unpublished_card_argument for {ref}")
            if not argument.opens_selector:
                return ActionRoot(composition=Composition("purchase_cards", ref))
        return ActionRoot(action=CompleteAction("buy", shop_entry=ref))

    def _bind_parent_arguments(self) -> list[JSONValue]:
        entries: list[JSONValue] = []
        for ref, row in self._lookup("choices").items():
            shop = self.type == "shop" and row.get("action") == "remove_card"
            rest = self.type == "rest" and _deck_option(row)
            if "used" in row:
                used, has_argument = row["used"], "card_argument" in row
                unused_ok = wire_index(row.get("price")) is not None and has_argument
                used_ok = row.get("enabled") is False and row.get("price") is None and not has_argument
                _require(shop and row.get("offer_kind") == "service" and row.get("kind") == "remove_card"
                         and "argument" in row and row["argument"] is None and isinstance(used, bool)
                         and (used_ok if used else unused_ok), "invalid native shop removal service status")
            if (shop and row.get("enabled") is False and "used" not in row) or "card_argument" not in row:
                continue
            raw = as_object(row["card_argument"])
            enabled = row.get("enabled")
            candidates = _keys(get(raw, "candidates"))
            minimum = wire_index(get(raw, "minimum"))
            if (not (shop or rest) or raw is None or not isinstance(enabled, bool) or candidates is None
                    or minimum is None or wire_index(get(raw, "maximum")) != minimum or raw.get("allow_repeated") is not False):
                raise ActionContractError("malformed parent card argument")
            opens = "submission" in raw
            ordered = raw.get("order") == "ordered"
            cook = rest and row.get("kind") == "COOK"
            fields = {"candidates", "minimum", "maximum", "allow_repeated", "order"}
            if opens:
                fields.add("submission")
            _require(raw.keys() == fields and (not opens or raw["submission"] == "open_selection" and enabled)
                     and (raw["order"] == "unordered" or cook and ordered) and (not shop or minimum == 1)
                     and (not cook or minimum == 2) and (not enabled or 0 < minimum <= len(candidates)),
                     "invalid parent card argument")
            cards = self._lookup("cards")
            _require(len(candidates) == len(set(candidates)) and all(get(cards.get(key), "zone") == "deck" for key in candidates),
                     "parent argument candidates must be distinct published deck instances")
            projected: JSONObject = {
                "kind": "removal_service" if shop else "rest_option", "key": ref, "enabled": _known(enabled),
                "card_argument": {**raw, "previews": {"state": "not_provided"}},
            }
            if rest:
                projected["option_kind"] = row["kind"]
            selection = CardSelection(candidates, minimum, minimum, ordered) if enabled and not opens else None
            self._parent_arguments[ref] = _ParentArgument(selection, opens)
            entries.append(projected)
        return entries

    def _bind_pending(self) -> tuple[JSONObject, tuple[PickerCandidate, ...], _SelectionRoute]:
        prompt = self.prompt
        minimum, requested = wire_index(get(prompt, "min_select")), wire_index(get(prompt, "max_select"))
        cancelable = get(prompt, "cancelable")
        ui, order = get(prompt, "selection_ui"), get(prompt, "selection_order")
        if (domain := self.publication.combat_domain) is None:
            parsed: list[PickerCandidate] = []
            raw_candidates = (self.typed.action_rows("candidates") if self.typed is not None
                              else as_rows(get(prompt, "candidates")))
            for raw in raw_candidates or ():
                ref, index = wire_string(get(raw, "ref")), wire_index(get(raw, "index"))
                if ref is None or index is None:
                    raise ActionContractError("pending card candidate lacks a reference or native index")
                parsed.append(PickerCandidate(ref, index))
            candidates = tuple(parsed)
        else:
            candidates = domain.candidates
        if (prompt is None or prompt.get("selection_order_schema") != "autospire-selection-order-v3"
                or prompt.get("allow_repeated") is not False or prompt.get("parameter_role") != "selected"
                or minimum is None or requested is None or not isinstance(cancelable, bool)
                or ui not in ("hand", "grid") or order not in ("ordered", "unordered") or not candidates):
            raise ActionContractError("invalid pending card selection contract")
        _require(("min_select" not in self.frame or wire_integer(self.frame["min_select"]) == minimum)
                 and ("max_select" not in self.frame or wire_integer(self.frame["max_select"]) == requested),
                 "card selection bounds disagree with the displayed counts")
        maximum, ordered = min(len(candidates), requested), order == "ordered"
        normalization = "submission_order_normalization" in prompt
        if normalization:
            _require(prompt["submission_order_normalization"] == "definition_ordinal_v1" and ordered
                     and ui == "grid" and minimum == requested == 5 and len(candidates) > 5 and not cancelable,
                     "invalid pending selection definition order")
        cards = self._lookup("cards")
        refs: list[str] = []
        draw_slots: list[int] = []
        seen: set[str] = set()
        definitions: dict[str, str] = {}
        for index, candidate in enumerate(candidates):
            ref = candidate.ref
            card = cards.get(ref)
            if candidate.index != index or card is None or ref in seen:
                raise ActionContractError("pending candidates must be distinct cards with matching native indices")
            refs.append(ref)
            seen.add(ref)
            zone = get(card, "zone")
            if normalization:
                definition = wire_string(get(card, "kind"))
                if zone != "deck" or definition is None or not _is_card_definition(definition):
                    raise ActionContractError("selection definition order requires permanent card definitions")
                definitions[ref] = definition
            if zone == "draw":
                draw_slots.append(index)
        has_public_order = "candidate_display_order_known" in prompt
        public_order = prompt.get("candidate_display_order_known")
        concealed_draw = (isinstance(public_order, bool) and not draw_slots
                          and self.publication.card_ref_scope == "combat_decision_v1"
                          and self.ext.get("combat_pile_inspection") in ("blocked", "unknown")
                          and all(get(cards.get(ref), "zone") == "offer" for ref in refs))
        _require(not has_public_order or isinstance(public_order, bool) and ui == "grid"
                 and (len(draw_slots) == len(candidates) or concealed_draw), "invalid draw display-order evidence")
        published_rows = candidates
        positions: tuple[int, ...] | None = None
        if not has_public_order and len(draw_slots) > 1 and ui == "grid":
            sorted_slots = sorted(draw_slots, key=lambda index: _utf16(refs[index]))
            ranks = list(range(len(candidates)))
            for slot, original in zip(draw_slots, sorted_slots, strict=True):
                ranks[slot] = original
            published_rows = tuple(candidates[index] for index in ranks)
            refs = [refs[index] for index in ranks]
            positions = tuple(ranks)
        # A zero-minimum native picker uses the same wire answer for cancel and an empty submit.
        can_cancel = minimum > 0 and cancelable
        fields: JSONObject = {
            "candidates": [{"kind": "reference", "key": ref} for ref in refs],
            "minimum": minimum, "maximum": maximum, "ui": ui, "order": order,
            "allow_repeated": False, "cancelable": can_cancel,
        }
        if normalization:
            fields["submission_order_normalization"] = prompt["submission_order_normalization"]
        if "transform_source" in prompt:
            _require(domain is None and is_darv_transform_prompt(prompt, len(candidates))
                     and all(get(cards.get(ref), "zone") == "deck" for ref in refs), "invalid native transform selection source")
            fields["transform_source"] = prompt["transform_source"]
        if (draw_slots or concealed_draw) and ui == "grid":
            fields["candidate_display_order"] = "native" if public_order is True else "unverified"
        selection = CardSelection(refs, minimum, maximum, ordered, can_cancel, definitions if normalization else None)
        return fields, published_rows, _SelectionRoute(selection, "select_cards", {}, positions)

    def _validate_coverage(self, action_count: int) -> None:
        if self.type in ("event", "crystal", "shop", "rest"):
            choices = self._lookup("choices")
            for ref, row in choices.items():
                if get(row, "enabled") is True and ref not in self._choices:
                    raise IncompleteActionDomain(f"missing_enabled_cli_choice for {ref}")
            header = "ABANDON_RUN_CONFIRMATION.header"
            if self.type == "event" and any(get(row, "page_key") == header for row in choices.values()):
                answers = ("GENERIC_POPUP.confirm", "GENERIC_POPUP.cancel")
                if len(choices) != len(answers) or action_count != len(answers):
                    raise IncompleteActionDomain("incomplete_trial_abandon_confirmation")
                for ref, row in choices.items():
                    index = wire_index(get(row, "index"))
                    if (index is None or index >= len(answers) or get(row, "event_id") != "EVENT.TRIAL"
                            or get(row, "page_key") != header or get(row, "enabled") is not True
                            or get(row, "option_key") != answers[index] or ref not in self._choices):
                        raise IncompleteActionDomain("incomplete_trial_abandon_confirmation")

        if self.type in ("card_reward", "bundle_select"):
            candidates = self._lookup("candidates")
            refs = set(candidates)
            if self.type == "card_reward":
                alternatives = self._lookup("alternatives")
                prompt = self.prompt or {}
                _require(bool(candidates) and all(key not in prompt or wire_integer(prompt[key]) == 1
                                                 for key in ("min_select", "max_select")), "invalid card reward bounds")
                for group, indexed in (("candidates", candidates), ("alternatives", alternatives)):
                    for index, row in enumerate(indexed.values()):
                        _require(wire_index(get(row, "index")) == index, f"reward {group} index disagrees with native position")
                _require(refs.isdisjoint(alternatives), "reward alternatives require their own references")
                has_skip = any((wire_string(get(row, "kind")) or "").lower() == "skip" for row in alternatives.values())
                _require("can_skip" not in self.frame or self.frame["can_skip"] is has_skip,
                         "card reward can_skip disagrees with its alternatives")
                refs.update(alternatives)
            if not refs <= self._choices:
                raise IncompleteActionDomain("unrouted_cli_choice_candidate")

        if self.type == "rewards" or self.type == "treasure" and self.stage == "revealed":
            for ref, row in self._lookup("rewards").items():
                if get(row, "enabled") is True and ref not in self._claims:
                    raise IncompleteActionDomain(f"missing_take_reward_route for {ref}")
                if self.type == "treasure" and ref not in self._drops:
                    raise IncompleteActionDomain(f"missing_treasure_skip_route for {ref}")


def _known(value: JSONValue) -> JSONObject:
    return {"state": "known", "value": value}


def _deck_option(choice: Mapping[str, JSONValue]) -> bool:
    return choice.get("action") == "choose_option" and choice.get("kind") in ("SMITH", "COOK")


def _require_choice(choice: Mapping[str, JSONValue] | None, row: _NativeAction, argument: str | None) -> None:
    if (choice is None or choice.get("action") != row.name or choice.get("enabled") is not True
            or "argument" not in choice or choice["argument"] != argument):
        raise ActionContractError(f"{row.name} disagrees with its scene entry")
    if argument is not None:
        _require(wire_index(choice.get("index")) == row.index(argument), f"{row.name} index disagrees with its scene entry")


def is_darv_transform_prompt(prompt: JSONObject, candidate_count: int) -> bool:
    return (prompt.get("kind") == "card_select" and prompt.get("source") == "DARV.pages.INITIAL.options.ASTROLABE"
            and prompt.get("transform_source") == "RELIC.ASTROLABE"
            and prompt.get("selection_order_schema") == "autospire-selection-order-v3"
            and prompt.get("selection_order") == "ordered" and prompt.get("selection_ui") == "grid"
            and prompt.get("allow_repeated") is False and prompt.get("parameter_role") == "selected"
            and wire_integer(prompt.get("min_select")) == wire_integer(prompt.get("max_select")) == 3
            and prompt.get("cancelable") is False and candidate_count > 3)
