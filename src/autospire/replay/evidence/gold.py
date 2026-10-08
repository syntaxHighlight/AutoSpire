"""Align recorded gold anchors with each native write, without net-delta inference.

The caller opts in only when native gold_history_version=1 is available. Source
actions, event choices, reward offers and enemy instances must already have been
validated by the converter. This module never executes an action or edits state.
"""

import copy
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any


@dataclass(frozen=True)
class GoldActor:
    ref: str
    kind: str
    slot: str | None = None


@dataclass(frozen=True)
class GoldAction:
    """A submitted, legal native action bound to its actual source record."""

    sequence: int
    action: str
    act: int
    floor: int
    room_kind: str | None
    phase: str
    choice_context: str | None = None
    choice_kind: str | None = None
    source_option_id: str | None = None
    actors: tuple[GoldActor, ...] = ()
    recorded_cost: int | None = None
    reward_kind: str | None = None
    removal_service_sequence: int | None = None


def _integer(value: Any, description: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"invalid {description}")
    return value


def _amount(value: Any) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float, str, Decimal)):
        raise ValueError("invalid native gold requested amount")
    try:
        result = Decimal(str(value))
    except InvalidOperation as error:
        raise ValueError("invalid native gold requested amount") from error
    if not result.is_finite() or result < 0:
        raise ValueError("invalid native gold requested amount")
    return result


class GoldLedger:
    """One ledger per reconstructed native run, never per combat or reload.

    ``observe_native`` receives the complete replay_evidence dictionary after
    each submitted action. Its append cursor is separate from the acceptance
    cursor: native effects can finish before their source records are read.
    Positive writes require one source gold record each, including refunds.
    Only independently bound v6 negative LoseGold writes can be reconstructed.
    """

    def __init__(
        self,
        initial_balance: int,
        *,
        recorder_version: int,
        player_kind: str,
        player_ref: str | None = None,
    ) -> None:
        self.balance = _integer(initial_balance, "initial gold balance")
        self.recorder_version = recorder_version
        self.player_kind = player_kind
        self.player_ref = player_ref
        self.cursor = 0
        self.records: list[dict[str, Any]] = []
        self._history: list[dict[str, Any]] = []
        self._actions: list[GoldAction | None] = []
        self._observed_balance = initial_balance
        self._deferred: tuple[dict[str, Any], dict[str, Any]] | None = None
        self._removal_services: dict[int, GoldAction] = {}

    def observe_native(
        self,
        evidence: Mapping[str, Any],
        action: GoldAction | None,
        *,
        native_balance: int,
    ) -> None:
        if evidence.get("gold_history_version") != 1:
            raise ValueError("missing native gold history evidence")
        incoming = evidence.get("gold_changes")
        if not isinstance(incoming, list):
            raise ValueError("invalid native gold history")
        if len(incoming) < len(self._history) or incoming[: len(self._history)] != self._history:
            raise ValueError("native gold history changed or cursor rolled back")
        added: list[dict[str, Any]] = []
        balance = self._observed_balance
        player_ref = self.player_ref
        for index, raw in enumerate(incoming[len(self._history) :], len(self._history)):
            if not isinstance(raw, Mapping):
                raise ValueError("invalid native gold entry")
            entry = copy.deepcopy(dict(raw))
            if type(entry.get("cursor")) is not int or entry["cursor"] != index:
                raise ValueError("native gold entry cursor mismatch")
            before = _integer(entry.get("before"), "native gold before")
            after = _integer(entry.get("after"), "native gold after")
            if (
                type(entry.get("delta")) is not int
                or entry["delta"] != after - before
                or after == before
            ):
                raise ValueError("native gold delta mismatch")
            if before != balance:
                raise ValueError("native gold balance chain mismatch")
            if entry.get("player_kind") != self.player_kind or not entry.get("player_ref"):
                raise ValueError("native gold player mismatch")
            if player_ref is None:
                player_ref = entry["player_ref"]
            if entry["player_ref"] != player_ref:
                raise ValueError("native gold player identity changed")
            operation = entry.get("operation")
            if operation == "lose_gold":
                amount = _amount(entry.get("requested"))
                if (
                    entry.get("loss_type") not in {"Lost", "Spent", "Stolen"}
                    or after != max(0, before - int(amount))
                    or after >= before
                ):
                    raise ValueError("invalid native gold loss")
            elif operation == "gain_gold":
                _amount(entry.get("requested"))
                if (
                    after <= before
                    or entry.get("loss_type") is not None
                    or type(entry.get("was_stolen_back")) is not bool
                ):
                    raise ValueError("invalid native gold gain")
            elif operation != "assignment":
                raise ValueError("unsupported native gold operation")
            balance = after
            added.append(entry)
        if _integer(native_balance, "native gold balance") != balance:
            raise ValueError("native gold history final balance mismatch")
        self._history.extend(added)
        self._actions.extend([action] * len(added))
        self._observed_balance = balance
        self.player_ref = player_ref
        if self._deferred is not None:
            event, reward = self._deferred
            if (
                action is None
                or action.sequence != reward["s"]
                or action.action != "take_reward"
                or action.reward_kind != "GoldReward"
            ):
                raise ValueError("deferred gold reward executed by unrelated action")
            self._deferred = None
            if not self._match_gain(event):
                raise ValueError("deferred gold reward did not produce native gain")

    def _omitted_loss_origin(self, entry: Mapping[str, Any], action: GoldAction | None) -> str:
        if entry.get("operation") != "lose_gold" or action is None:
            raise ValueError("unbound native gold loss")
        if any(entry.get(key) != getattr(action, key) for key in ("act", "floor", "room_kind")):
            raise ValueError("native gold loss location mismatch")
        # Both recorders suppress generic negative gold rows for merchant
        # payments. A separately recorded purchase cost is explicit evidence.
        payment = action if (
            action.action in {"buy_card", "buy_relic", "buy_potion", "remove_card"}
            and action.phase == "shop"
        ) else None
        if (action.action == "select_cards" and action.phase == "card_select"
                and action.removal_service_sequence is not None):
            service = self._removal_services.get(action.removal_service_sequence)
            if (service is not None and service.sequence < action.sequence
                    and all(getattr(service, key) == getattr(action, key)
                            for key in ("act", "floor", "room_kind", "recorded_cost"))):
                payment = service
        if (
            payment is not None and entry["loss_type"] == "Spent"
            and type(action.recorded_cost) is int
            and action.recorded_cost == _amount(entry["requested"])
            and entry.get("actor_ref") is None and entry.get("cause_ref") is None
        ):
            if entry["delta"] != -action.recorded_cost or any(
                row.get("payment_source_sequence") == payment.sequence
                and row["origin"] == "recorded_native_shop_gold_loss" for row in self.records
            ):
                raise ValueError("source purchase does not prove repeated or partial payment")
            return "recorded_native_shop_gold_loss"
        if self.recorder_version != 6:
            raise ValueError("unrecorded gold loss outside v6")
        if entry["loss_type"] == "Stolen":
            actors = [actor for actor in action.actors if actor.ref == entry.get("actor_ref")]
            if (
                action.action != "end_turn"
                or action.phase != "combat_play"
                or entry.get("cause_kind") != "POWER.THIEVERY_POWER"
                or not entry.get("cause_ref")
                or len(actors) != 1
                or actors[0].kind != entry.get("actor_kind")
                or actors[0].kind != "MONSTER.GREMLIN_MERC"
                or (actors[0].slot is not None and actors[0].slot != entry.get("actor_slot"))
            ):
                raise ValueError("unbound native gold theft actor")
            return "v6_native_thievery_loss"
        if entry.get("actor_ref") is not None or entry.get("cause_ref") is not None:
            raise ValueError("unsupported native gold loss actor")
        if (
            action.action == "choose_option"
            and action.phase == "event_choice"
            and isinstance(action.room_kind, str)
            and action.room_kind.startswith("EVENT.")
            and action.choice_context == action.room_kind
            and action.choice_kind is not None
            and action.choice_kind == action.source_option_id
        ):
            return "v6_native_event_gold_loss"
        raise ValueError("unsupported source action for omitted gold loss")

    def _accept(self, *, origin: str, source_sequence: int | None) -> None:
        entry = self._history[self.cursor]
        if entry["before"] != self.balance:
            raise ValueError("accepted gold balance chain mismatch")
        action = self._actions[self.cursor]
        self.records.append(
            {
                **copy.deepcopy(entry),
                "native_cursor": self.cursor,
                "source_sequence": source_sequence,
                "action_sequence": action.sequence if action else None,
                "payment_source_sequence": (
                    action.removal_service_sequence if action.removal_service_sequence is not None
                    else action.sequence
                ) if action and origin == "recorded_native_shop_gold_loss" else None,
                "origin": origin,
            }
        )
        self.balance = entry["after"]
        self.cursor += 1

    def _losses(self, *, checked_at: int | None) -> None:
        while self.cursor < len(self._history):
            entry = self._history[self.cursor]
            if entry["operation"] == "assignment":
                raise ValueError("unverified native gold assignment")
            if entry["delta"] >= 0:
                break
            origin = self._omitted_loss_origin(entry, self._actions[self.cursor])
            self._accept(origin=origin, source_sequence=None)
            self.records[-1]["checked_at_sequence"] = checked_at

    def _match_gain(self, event: Mapping[str, Any]) -> bool:
        value = _integer(event.get("gold"), "recorded gold gain")
        self._losses(checked_at=event.get("s"))
        if self.cursor == len(self._history):
            return False
        entry = self._history[self.cursor]
        if entry["operation"] != "gain_gold" or entry["delta"] <= 0:
            raise ValueError("recorded gold gain lacks native gain")
        if entry["after"] != value or ("d" in event and event["d"] != entry["delta"]) or any(
            entry.get(key) != event.get(key) for key in ("act", "floor")
        ):
            raise ValueError("recorded gold gain mismatch")
        self._accept(origin="recorded_native_gold_gain", source_sequence=event.get("s"))
        return True

    def source_gain(
        self, event: Mapping[str, Any], *, following_reward: Mapping[str, Any] | None = None
    ) -> None:
        """Match a single AfterGoldGained source record, including a refund.

        Normal GoldReward logs the gain before its resolve action. Only that
        immediate same-location resolve can defer this anchor; its submission
        must call before_action, and observe_native must complete the match.
        """
        if self._deferred is not None:
            raise ValueError("previous source gold reward still deferred")
        if event.get("t") != "gold":
            raise ValueError("invalid source gold gain record")
        if (event.get("mine", True) is not True or event.get("src") is not None
                or ("d" in event and (type(event["d"]) is not int or event["d"] <= 0))):
            raise ValueError("contradictory source gold gain metadata")
        if self._match_gain(event):
            return
        if (
            following_reward is None
            or following_reward.get("t") != "resolve"
            or following_reward.get("reward_kind") != "GoldReward"
            or type(event.get("s")) is not int
            or following_reward.get("s") != event["s"] + 1
            or following_reward.get("decision_id") is None
            or any(
                event.get(key) is None or event.get(key) != following_reward.get(key)
                for key in ("act", "floor")
            )
        ):
            raise ValueError("recorded gold gain absent from native history")
        _integer(following_reward.get("gold"), "recorded reward amount")
        self._deferred = (copy.deepcopy(dict(event)), copy.deepcopy(dict(following_reward)))

    def source_loss(self, event: Mapping[str, Any]) -> None:
        """Consume one explicitly recorded v7 debit, including after v6 reload."""
        if (self.recorder_version != 7 or event.get("t") != "gold"
                or type(event.get("d")) is not int or event["d"] >= 0
                or event.get("mine", True) is not True):
            raise ValueError("invalid source gold loss record")
        if self._deferred is not None or self.cursor == len(self._history):
            raise ValueError("recorded gold loss absent from native history")
        entry = self._history[self.cursor]
        action = self._actions[self.cursor]
        if (entry.get("operation") != "lose_gold" or action is None
                or type(event.get("s")) is not int or event["s"] < action.sequence
                or entry["after"] != _integer(event.get("gold"), "recorded gold loss")
                or entry["delta"] != event["d"]
                or str(entry.get("loss_type")).lower() != event.get("src")
                or any(entry.get(key) != event.get(key) for key in ("act", "floor"))):
            raise ValueError("recorded gold loss mismatch")
        self._accept(origin="recorded_native_gold_loss", source_sequence=event["s"])

    def source_snapshot(self, event: Mapping[str, Any], *, field: str = "gold_on_hand") -> None:
        """A snapshot confirms the ledger; it never skips an unmatched gain."""
        if self._deferred is not None:
            raise ValueError("source gold snapshot before deferred reward completion")
        value = _integer(event.get(field), "recorded gold snapshot")
        self._losses(checked_at=event.get("s"))
        if self.cursor != len(self._history):
            raise ValueError("gold snapshot would hide unmatched native gain")
        if value != self.balance:
            raise ValueError("recorded gold snapshot mismatch")

    def before_action(self, action: GoldAction, *, native_balance: int) -> None:
        """Prevent unresolved gold effects from crossing unrelated inputs."""
        if self._deferred is not None:
            _, reward = self._deferred
            if (
                action.sequence != reward["s"]
                or action.action != "take_reward"
                or action.reward_kind != "GoldReward"
            ):
                raise ValueError("deferred gold reward crossed unrelated action")
            self._losses(checked_at=action.sequence)
            if self.cursor != len(self._history) or native_balance != self.balance:
                raise ValueError("deferred reward has unvalidated preceding gold")
            return
        self.finish_boundary(native_balance, sequence=action.sequence)
        if action.action == "remove_card" and action.phase == "shop":
            if (type(action.recorded_cost) is not int or action.recorded_cost < 0
                    or action.sequence in self._removal_services):
                raise ValueError("missing or duplicate source removal service proof")
            self._removal_services[action.sequence] = action

    def finish_boundary(self, native_balance: int, *, sequence: int | None = None) -> None:
        if self._deferred is not None:
            raise ValueError("unmatched deferred source gold reward")
        self._losses(checked_at=sequence)
        if self.cursor != len(self._history):
            raise ValueError("unmatched native gold gain")
        if _integer(native_balance, "native gold balance") != self.balance:
            raise ValueError("gold boundary balance mismatch")

    def resume(
        self, event: Mapping[str, Any], *, recorder_version: int, native_balance: int
    ) -> None:
        """A reconstructed reload keeps its ledger; saved gold is an assertion."""
        self.finish_boundary(native_balance, sequence=event.get("s"))
        self.source_snapshot(event, field="gold")
        if recorder_version != self.recorder_version and (
            self.recorder_version,
            recorder_version,
        ) != (6, 7):
            raise ValueError("unsupported gold recorder transition")
        self.recorder_version = recorder_version
