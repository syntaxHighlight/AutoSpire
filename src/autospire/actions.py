"""Public action projection and revision-bound native routing."""

from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import pairwise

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


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ActionContractError(message)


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


CANCEL_ACTION = CompleteAction("choose", control="cancel")


@dataclass(frozen=True, slots=True)
class Composition:
    kind: str
    key: str | None = None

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
    _definitions: tuple[str, ...] | None = field(repr=False)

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
        object.__setattr__(self, "candidates", candidates)
        object.__setattr__(self, "minimum", minimum)
        object.__setattr__(self, "maximum", maximum)
        object.__setattr__(self, "ordered", ordered)
        object.__setattr__(self, "cancelable", cancelable)
        object.__setattr__(self, "indices", indices)
        object.__setattr__(self, "_definitions", None if definitions is None else tuple(definitions[key] for key in candidates))

    def indices_for(self, picks: Sequence[str]) -> tuple[int, ...] | None:
        if not self.minimum <= len(picks) <= self.maximum:
            return None
        indices: list[int] = []
        for key in picks:
            index = self.indices.get(key)
            if index is None:
                return None
            indices.append(index)
        if self.ordered:
            if len(set(indices)) != len(indices):
                return None
            # Published card definition IDs use ASCII, so string order matches native ordinal order.
            definitions = self._definitions
            if definitions is not None and any(definitions[left] > definitions[right] for left, right in pairwise(indices)):
                return None
        elif any(left >= right for left, right in pairwise(indices)):
            return None
        return tuple(indices)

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
        definitions = self._definitions
        if definitions is None or len(set(definitions)) != len(definitions):
            return None
        return composition.complete(tuple(key for _, key in sorted(zip(definitions, self.candidates, strict=True))))


class ActionSpace:
    def __init__(self, roots: Sequence[ActionRoot], selections: Mapping[Composition, CardSelection]) -> None:
        if not roots:
            raise IncompleteActionDomain("empty active domain")
        self.roots = tuple(roots)
        self._selections = selections

    @property
    def forced_action(self) -> CompleteAction | None:
        if len(self.roots) != 1:
            return None
        root = self.roots[0]
        if root.composition is None:
            return root.action
        return self._selections[root.composition].forced_completion(root.composition)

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
        tool = row.argument(1, "tool", "value")
        x, y = wire_index(row.argument(2, "x", "value")), wire_index(row.argument(3, "y", "value"))
        ref = wire_string(get(choice, "cell_ref"))
        if (not isinstance(tool, str) or tool not in ("small", "big")
                or x is None or y is None or x > 10 or y > 10 or ref is None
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
