"""Conditional action choices backed by the engine's legal action enumeration."""

import json
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

from game.action_ir import ACTION_IR_SCHEMA, ActionParameter, validate_parameters
from game.action_structure import ActionStructure, build_action_structure
from game.selection_order import SelectionOrder, selection_order
from game.wire import ProtocolError, decision_response


@dataclass(frozen=True)
class CardSelection:
    candidates: dict[str, int]
    minimum: int
    maximum: int
    cancelable: bool = False
    selection_order: SelectionOrder = 'unknown'

    @classmethod
    def parse(cls, prompt: dict[str, Any]) -> "CardSelection":
        minimum, maximum = prompt.get("min_select"), prompt.get("max_select")
        cancelable = prompt.get("cancelable", False)
        if type(cancelable) is not bool:
            raise ProtocolError("invalid selection cancellation flag")
        entries = prompt.get("candidates")
        if not isinstance(entries, list) or type(minimum) is not int or type(maximum) is not int:
            raise ProtocolError("malformed selection bounds")
        candidates: dict[str, int] = {}
        for entry in entries:
            if not isinstance(entry, dict):
                raise ProtocolError('invalid selection candidate')
            ref, index = entry.get("ref"), entry.get("index")
            if (
                not isinstance(ref, str)
                or not ref
                or ref == "finish"
                or ref in candidates
                or type(index) is not int
                or index < 0
                or index in candidates.values()
            ):
                raise ProtocolError("invalid selection candidate")
            candidates[ref] = index
        if not 0 <= minimum <= maximum or minimum > len(candidates):
            raise ProtocolError("impossible selection bounds")
        return cls(candidates, minimum, min(maximum, len(candidates)), cancelable,
                   selection_order(prompt))

    def options(self, prefix: tuple[str, ...]) -> tuple[str, ...]:
        # This compatibility helper historically receives a start-token slot;
        # ActionSpace itself validates the real start token through the grammar.
        cursor = self._structure.cursor(('select_cards', *prefix[1:]))
        return self._structure.choices(cursor)

    @cached_property
    def _structure(self) -> ActionStructure:
        return build_action_structure(ActionSpace('selection', {}, self))


@dataclass(frozen=True)
class ActionSpace:
    revision: str
    commands: dict[tuple[str, ...], dict[str, Any]]
    selection: CardSelection | None = None
    terminal: bool = False
    parameters: dict[tuple[str, ...], tuple[ActionParameter, ...]] = field(default_factory=dict)

    @classmethod
    def from_structure(cls, structure: ActionStructure) -> 'ActionSpace':
        selection = None if structure.candidates is None else CardSelection(
            dict(structure.candidates), structure.minimum, structure.maximum, structure.cancelable,
            structure.selection_order)
        result = cls(structure.revision,
                     {tokens: json.loads(command) for tokens, command in structure.commands},
                     selection, structure.terminal,
                     {tokens: parameters for (tokens, _), parameters in zip(
                         structure.commands, structure.parameters, strict=True)})
        result.__dict__['structure'] = structure
        return result

    @classmethod
    def from_response(cls, raw: dict[str, Any]) -> "ActionSpace":
        raw = decision_response(raw)
        extension = raw.get("autospire", {})
        if extension.get("schema") not in {"autospire-observation-v1", "autospire-observation-v2"}:
            raise ProtocolError("missing action extension")
        if extension.get('action_ir_schema') != ACTION_IR_SCHEMA:
            raise ProtocolError('invalid action IR schema')
        revision = extension.get("revision")
        if not isinstance(revision, str) or not revision:
            raise ProtocolError("missing action revision")
        sources = {
            c["ref"]: ("card_index", c["index"]) for c in extension["cards"] if c["zone"] == "hand"
        }
        sources.update({p["ref"]: ("potion_index", p["index"]) for p in extension["potions"]})
        targets = {e["ref"]: e["index"] for e in extension["enemies"] or []}
        nodes = {n["ref"]: n for n in extension.get("map", [])}
        choices = {c["ref"]: c for c in extension.get("choices", [])}
        choice_arguments = {
            "choose_option": "option_index",
            "buy_card": "card_index",
            "buy_relic": "relic_index",
            "buy_potion": "potion_index",
            "remove_card": None,
            "leave_room": None,
        }
        rewards = {r["ref"]: r for r in extension.get("rewards", [])}
        prompt = extension.get("prompt")
        reward_cards: dict[str, int] = {}
        reward_alternatives: dict[str, int] = {}
        bundles: dict[str, int] = {}
        if isinstance(prompt, dict) and prompt.get("kind") in {"card_reward", "bundle_select"}:
            if raw.get("decision") != prompt["kind"]:
                raise ProtocolError("reward prompt conflicts with decision")
            for entries, destination in (
                (
                    prompt["candidates"],
                    reward_cards if prompt["kind"] == "card_reward" else bundles,
                ),
                (prompt.get("alternatives", []), reward_alternatives),
            ):
                for entry in entries:
                    ref, index = entry["ref"], entry["index"]
                    if (
                        not isinstance(ref, str)
                        or not ref
                        or ref in destination
                        or type(index) is not int
                        or index < 0
                        or index in destination.values()
                    ):
                        raise ProtocolError("invalid reward candidate")
                    destination[ref] = index
        commands: dict[tuple[str, ...], dict[str, Any]] = {}
        parameters: dict[tuple[str, ...], tuple[ActionParameter, ...]] = {}
        for entry in extension["legal_actions"]:
            tokens = tuple(entry["tokens"])
            if not tokens or not all(isinstance(t, str) and t for t in tokens):
                raise ProtocolError("malformed action tokens")
            kind = tokens[0]
            expected_args: dict[str, int] = {}
            if kind in {"take_reward", "skip_reward"}:
                if (
                    raw.get("decision") != "reward_screen"
                    or len(tokens) != 2
                    or tokens[1] not in rewards
                ):
                    raise ProtocolError("invalid reward reference")
                reward = rewards[tokens[1]]
                if kind == "take_reward" and reward["enabled"] is not True:
                    raise ProtocolError("disabled reward")
                if type(reward["index"]) is not int or reward["index"] < 0:
                    raise ProtocolError("invalid reward index")
                expected_args["reward_index"] = reward["index"]
            elif kind == "leave_rewards":
                if raw.get("decision") != "reward_screen" or len(tokens) != 1:
                    raise ProtocolError("invalid reward exit")
            elif kind == "end_turn":
                if len(tokens) != 1:
                    raise ProtocolError("invalid end turn arguments")
            elif kind in choice_arguments:
                if len(tokens) != 2 or tokens[1] not in choices:
                    raise ProtocolError("invalid visible choice reference")
                choice = choices[tokens[1]]
                argument = choice_arguments[kind]
                if (
                    choice["action"] != kind
                    or choice["enabled"] is not True
                    or choice["argument"] != argument
                ):
                    raise ProtocolError("disabled or mismatched visible choice")
                if argument is not None:
                    if type(choice["index"]) is not int or choice["index"] < 0:
                        raise ProtocolError("invalid visible choice index")
                    expected_args[argument] = choice["index"]
            elif kind in {"select_card_reward", "select_reward_alternative"}:
                choices = reward_cards if kind == "select_card_reward" else reward_alternatives
                if len(tokens) != 2 or tokens[1] not in choices:
                    raise ProtocolError("invalid reward reference")
                expected_args[
                    "card_index" if kind == "select_card_reward" else "alternative_index"
                ] = choices[tokens[1]]
            elif kind == "select_bundle":
                if len(tokens) != 2 or tokens[1] not in bundles:
                    raise ProtocolError("invalid bundle reference")
                expected_args["bundle_index"] = bundles[tokens[1]]
            elif kind == "select_map_node":
                if len(tokens) != 2 or tokens[1] not in nodes:
                    raise ProtocolError("invalid map node reference")
                expected_args = {"col": nodes[tokens[1]]["col"], "row": nodes[tokens[1]]["row"]}
            elif kind in {"play_card", "use_potion", "discard_potion"}:
                if len(tokens) not in {2, 3} or tokens[1] not in sources:
                    raise ProtocolError("invalid source reference")
                key, index = sources[tokens[1]]
                if key != ("card_index" if kind == "play_card" else "potion_index"):
                    raise ProtocolError("wrong action source type")
                expected_args[key] = index
                if len(tokens) == 3:
                    if kind == "discard_potion" or tokens[2] not in targets:
                        raise ProtocolError("invalid target reference")
                    expected_args["target_index"] = targets[tokens[2]]
            else:
                raise ProtocolError(f"unsupported action kind: {kind}")
            expected = {"cmd": "action", "action": kind, "args": expected_args}
            if entry["command"] != expected:
                raise ProtocolError("action reference/command mismatch")
            if tokens in commands:
                raise ProtocolError("duplicate action sequence")
            commands[tokens] = expected
            raw_parameters = entry.get('parameters')
            if not isinstance(raw_parameters, list):
                raise ProtocolError('invalid action parameters')
            arguments = tuple(ActionParameter.from_dict(item) for item in raw_parameters)
            validate_parameters(kind, tokens[1:], arguments)
            parameters[tokens] = arguments
        for tokens in commands:
            if any(tokens[:i] in commands for i in range(1, len(tokens))):
                raise ProtocolError("ambiguous action termination")
        selection = None
        if prompt is not None:
            if not isinstance(prompt, dict) or prompt.get("kind") not in {
                "card_select",
                "card_reward",
                "bundle_select",
            }:
                raise ProtocolError("unsupported selection prompt")
            if prompt["kind"] == "card_select":
                if raw.get("decision") != "card_select" or commands:
                    raise ProtocolError("selection prompt conflicts with decision")
                selection = CardSelection.parse(prompt)
        terminal = raw.get("decision") == "game_over"
        if terminal and (commands or selection is not None or type(raw.get("victory")) is not bool):
            raise ProtocolError("invalid terminal decision")
        return cls(revision, commands, selection, terminal, parameters)

    @cached_property
    def structure(self) -> ActionStructure:
        return build_action_structure(self)

    def options(self, prefix: tuple[str, ...]) -> tuple[str, ...]:
        return self.structure.choices(self.structure.cursor(prefix))

    def command(self, prefix: tuple[str, ...], *, revision: str) -> dict[str, Any]:
        if revision != self.revision:
            raise ProtocolError("stale action revision")
        return self.structure.complete_command(self.structure.cursor(prefix), revision=revision)

    def validate_command(self, command: dict[str, Any]) -> None:
        if self.selection is None:
            if command not in self.commands.values():
                raise ProtocolError("illegal decision command")
            return
        args = command.get("args")
        if not isinstance(args, dict) or not isinstance(args.get("indices"), str):
            raise ProtocolError("invalid selection command")
        by_index = {str(index): ref for ref, index in self.selection.candidates.items()}
        indices = args["indices"].split(",") if args["indices"] else []
        if any(index not in by_index for index in indices):
            raise ProtocolError("invalid selection indices")
        prefix = ("select_cards", *(by_index[index] for index in indices), "finish")
        expected = self.command(prefix, revision=self.revision)
        if self.selection.selection_order == 'unordered':
            # Native commands may arrive in any legal permutation. Outgoing
            # commands still use complete_command's numeric canonical order.
            expected['args']['indices'] = args['indices']
        if command != expected:
            raise ProtocolError("illegal decision command")

    def tokens(self, command: dict[str, Any], *, revision: str) -> tuple[str, ...]:
        """Resolve a concrete engine command against this decision's legal instances.

        Only proven unordered selections are canonicalized; no combinations are
        enumerated. Never reuse references from another decision, even when model
        IDs are identical.
        """
        if revision != self.revision:
            raise ProtocolError("stale action revision")
        self.validate_command(command)
        if self.selection is not None:
            by_index = {str(index): ref for ref, index in self.selection.candidates.items()}
            text = command["args"]["indices"]
            indices = text.split(",") if text else []
            selected = self.structure.canonical_selected(tuple(by_index[index] for index in indices))
            return ("select_cards", *selected, "finish")
        matches = [tokens for tokens, candidate in self.commands.items() if candidate == command]
        if len(matches) != 1:
            raise ProtocolError("ambiguous decision command")
        return matches[0]
