"""Resources rules within one replay execution attempt."""

import collections

import autospire.replay.evidence.energy as energy_adapter
import autospire.replay.evidence.terminal as terminal_adapter
from autospire.replay.evidence.gold import GoldAction, GoldActor, GoldLedger
from autospire.replay.evidence.v6_hp import (
    paired_legacy_damage,
    plan_book_shop_heal,
)

from .boundaries import require_source_idle


class ResourceLedger:
    def __init__(self, header):
        self.deferred_energy_translations = []
        self.energy_translation_cursor = None
        self.removal_cost = None
        self.gold_removal_service = None
        self.source_shop = None
        self.source_shop_room_sequence = None
        self.pending_shop_relic = None
        self.normalized_shop_relic_purchases = []
        self.membership_payment = None
        self.normalized_shop_payments = []
        self.expected_hp = None
        self.hp_before_current_event = None
        self.hp_before_previous_event = None
        self.normalized_hp = []
        self.pending_book_shop_heal = None
        self.paired_hp_hits = []
        self.paired_hp_losses = []
        self.enemy_hp = {}
        self.expected_energy = None
        self.unresolved_turn_energy = False
        self.expected_gold = None
        self.gold_ledger = None
        self.deferred_gold_reward_sequence = None
        self.expected_potions = collections.Counter(
            p["id"] for p in header.get("potions", []) if "id" in p
        )
        self.resume_hp_updated = False
        self.resume_gold_updated = False

    def seed_saved(self, saved, *, allow_missing_potion_id=False):
        self.expected_hp, self.expected_gold = saved["current_hp"], saved["gold"]
        self.expected_potions = collections.Counter(
            potion["id"].split(".", 1)[1]
            for potion in saved.get("potions", [])
            if potion is not None and (not allow_missing_potion_id or potion.get("id") is not None)
        )

    def before_source(self):
        self.hp_before_previous_event = self.hp_before_current_event
        self.hp_before_current_event = self.expected_hp

    def before_action(self, run, prefix):
        action = self.gold_action(run, prefix) if self.gold_ledger is not None else None
        if self.gold_ledger is not None:
            self.gold_ledger.before_action(action, native_balance=run.state["player"]["gold"])
            self.expected_gold = self.gold_ledger.balance
        return action

    def after_action(self, run, action, prefix):
        if self.gold_ledger is not None:
            self.gold_ledger.observe_native(
                run.state.get("replay_evidence", {}),
                action,
                native_balance=run.state["player"]["gold"],
            )
            if self.deferred_gold_reward_sequence == run.seq:
                self.deferred_gold_reward_sequence = None
            self.expected_gold = self.gold_ledger.balance
        if (
            prefix[0] == "select_cards"
            and self.gold_removal_service is not None
            and run.state["decision"] == "shop"
        ):
            self.gold_removal_service = None

    def checkpoint(self, state, *, enemies, creature_enabled, check, checks):
        if self.expected_gold is not None:
            check(state["player"]["gold"] == self.expected_gold, "gold mismatch")
            checks["gold"] += 1
        if self.expected_hp is not None:
            check(
                state["player"]["hp"] == self.expected_hp,
                f"player HP mismatch local={state['player']['hp']} expected={self.expected_hp}",
            )
            checks["player_hp"] += 1
        if state["decision"] == "combat_play" and not creature_enabled:
            for local, stats in zip(state["autospire"]["enemies"], state["enemies"]):
                cid = next((key for key, ref in enemies.items() if ref == local["ref"]), None)
                check(cid is not None, "unmapped spawned enemy")
                check(
                    stats["hp"] == self.enemy_hp[cid],
                    f"enemy HP mismatch cid={cid} local={stats['hp']} expected={self.enemy_hp[cid]}",
                )
                checks["enemy_hp"] += 1

    def observe_start(self, run):
        if (
            run.recorder_version == 6
            and run.state.get("replay_evidence", {}).get("gold_history_version") == 1
        ):
            self.gold_ledger = GoldLedger(
                run.state["player"]["gold"],
                recorder_version=6,
                player_kind="CHARACTER." + run.h["character"],
            )
            self.gold_ledger.observe_native(
                run.state["replay_evidence"], None, native_balance=run.state["player"]["gold"]
            )
            self.expected_gold = self.gold_ledger.balance

    def gold_boundary(self, run):
        if self.gold_ledger is not None:
            self.gold_ledger.finish_boundary(run.state["player"]["gold"], sequence=run.seq)
            self.expected_gold = self.gold_ledger.balance

    def gold_action(self, run, prefix):
        if self.membership_payment is not None:
            self.membership_payment.require_input(prefix, run.e)
        choice = next(
            (
                c
                for c in run.state["autospire"].get("choices") or []
                if len(prefix) > 1 and c["ref"] == prefix[1]
            ),
            None,
        )
        reward = next(
            (
                r
                for r in run.state["autospire"].get("rewards") or []
                if len(prefix) > 1 and r["ref"] == prefix[1]
            ),
            None,
        )
        room_kind = None
        if run.current_room is not None:
            if run.current_room.get("kind") == "event":
                room_kind = "EVENT." + run.current_room["id"]
            elif run.current_room.get("kind") == "combat":
                room_kind = "ENCOUNTER." + run.current_room["id"]
        service = (
            self.gold_removal_service if prefix[0] in {"remove_card", "select_cards"} else None
        )
        purchase = (
            self.pending_shop_relic
            if (
                self.pending_shop_relic is not None
                and prefix[0] == "buy_relic"
                and prefix[1] == self.pending_shop_relic.choice_ref
                and run.seq == self.pending_shop_relic.trace[0]["s"]
            )
            else None
        )
        if service is not None:
            run.check(
                run.current_room is not None
                and run.current_room["s"] == service["room_sequence"]
                and all(run.e.get(k) == service[k] for k in ("act", "floor")),
                "unbound gold removal continuation",
            )
        return GoldAction(
            sequence=run.seq,
            action=prefix[0],
            act=run.e.get("act"),
            floor=run.e.get("floor"),
            room_kind=room_kind,
            phase=run.state["decision"],
            choice_context=choice.get("context", "").split(":", 1)[0] if choice else None,
            choice_kind=choice["kind"] if choice else None,
            source_option_id=run.e.get("option_id") if run.e.get("t") == "outcome" else None,
            actors=tuple(
                GoldActor(actor["ref"], actor["kind"], actor.get("slot"))
                for actor in run.state["autospire"].get("enemies") or []
                if actor["ref"] in run.em.values()
            ),
            recorded_cost=(
                self.membership_payment.cost
                if self.membership_payment is not None
                else service["cost"]
                if service
                else purchase.cost
                if purchase
                else run.e.get("cost_current")
                if run.e.get("t") == "buy"
                else None
            ),
            removal_service_sequence=service["sequence"]
            if service and prefix[0] == "select_cards"
            else None,
            reward_kind=run.e.get("reward_kind")
            if reward is not None and run.e.get("t") == "resolve"
            else None,
        )

    def bind_gold_removal_service(self, run, index, native_cost):
        run.check(
            run.current_room is not None
            and self.source_shop is not None
            and self.source_shop_room_sequence == run.current_room["s"]
            and all(
                run.e.get(k) == self.source_shop.get(k) == run.current_room.get(k)
                for k in ("act", "floor")
            ),
            "missing source shop removal price",
        )
        run.check(
            self.source_shop.get("removal_stocked") is True
            and type(self.source_shop.get("removal_cost")) is int
            and self.source_shop["removal_cost"] == native_cost,
            "source shop removal price mismatch",
        )
        picked = False
        receipt = None
        for following in run.logs[index + 1 :]:
            if following["t"] in {
                "room",
                "room_exit",
                "act",
                "header",
                "replay_resume",
                "replay_pause",
                "end",
                "decision",
            }:
                break
            run.check(
                all(following.get(k) == run.e.get(k) for k in ("act", "floor")),
                "shop removal effect location mismatch",
            )
            if following["t"] == "pick":
                run.check(
                    not picked and following.get("selector") == "human",
                    "ambiguous source shop removal selection",
                )
                if following.get("n_picked") == 0:
                    break
                picked = True
            if following["t"] == "buy":
                run.check(
                    picked
                    and following.get("kind") == "removal_service"
                    and following.get("cost_resource") == "gold"
                    and following.get("cost_current") == native_cost,
                    "missing source shop removal receipt",
                )
                receipt = following
                break
        run.check(not picked or receipt is not None, "missing source shop removal receipt")
        return {
            "sequence": run.seq,
            "room_sequence": run.current_room["s"],
            "act": run.e["act"],
            "floor": run.e["floor"],
            "cost": native_cost,
            "receipt_sequence": receipt["s"] if receipt else None,
        }

    def source_resources(self, run):
        run.source_creature_resources()
        if run.t in ("hp", "max_hp") and run.e.get("dst") == "player":
            if terminal_adapter.recording_exit_hp_cleanup(
                run.logs, run.index, run.state, recorder_version=run.recorder_version
            ):
                require_source_idle(run, "recording-exit cleanup", allow_finished_combat=True)
                run.require_native_obligations_idle("recording-exit cleanup")
                run.inputs.checkpoint(run)
                self.normalized_hp.append(
                    {
                        "sequence": run.seq,
                        "source_hp": run.e["hp"],
                        "native_hp": run.state["player"]["hp"],
                        "origin": "recording_exit_process_teardown",
                    }
                )
                run.checks["recording_exit_process_teardown"] += 1
                return True
            run.check(
                run.t != "max_hp" or run.passive_hp.pending is None,
                "passive player maximum HP change unsupported",
            )
            if run.e.get("replay_hp_origin"):
                run.check(type(run.e.get("hp")) is int and run.e["hp"] >= 0, "invalid v6 player HP")
                self.normalized_hp.append(
                    {"sequence": run.seq, "origin": run.e["replay_hp_origin"]}
                )
                run.checks["v6_player_hp_normalized"] += 1
            book_heal = plan_book_shop_heal(
                run.logs,
                run.index,
                recorder_version=run.recorder_version,
                state=run.state,
                room=run.current_room,
                expected_hp=self.expected_hp,
            )
            if book_heal is not None:
                run.check(
                    run.checkpoint_execution is None,
                    "Book shop healing unsupported with checkpoint resource owner",
                )
                run.inputs.checkpoint(
                    run
                )  # Prove the real prior HP and all existing consumers first.
                self.pending_book_shop_heal = book_heal
                return True  # Heal Prefix is a request; the adjacent actual buy owns its write.
            self.expected_hp = (
                run.proved_passive_hp if run.proved_passive_hp is not None else run.e["hp"]
            )
            if run.resumed_room is not None:
                self.resume_hp_updated = True
        if run.t == "hit":
            if run.e.get("dst") in ("player", run.h["character"]):
                run.check(self.expected_hp is not None, "missing player HP baseline")
                pairing = (
                    paired_legacy_damage(
                        run.e,
                        run.logs[run.index - 1],
                        self.hp_before_previous_event,
                        self.expected_hp,
                        character=run.h["character"],
                    )
                    if run.recorder_version == 6
                    else None
                )
                if pairing is not None:
                    self.paired_hp_hits.append(pairing)
                    run.checks["v6_hp_hit_paired"] += 1
                else:
                    self.expected_hp = max(0, self.expected_hp - run.e["dmg"])
            elif not run.creature_enabled and run.e.get("dst_cid") in self.enemy_hp:
                self.enemy_hp[run.e["dst_cid"]] = max(
                    0, self.enemy_hp[run.e["dst_cid"]] - run.e["dmg"]
                )
        if run.t == "hp_loss":
            previous = run.logs[run.index - 1]
            if run.recorder_version == 6:
                pairing = paired_legacy_damage(
                    run.e,
                    previous,
                    self.hp_before_previous_event,
                    self.expected_hp,
                    character=run.h["character"],
                )
                if pairing is not None:
                    self.paired_hp_losses.append(pairing)
                    run.checks["v6_hp_loss_paired"] += 1
            run.check(
                previous["t"] == "hp"
                and previous.get("dst") == "player"
                and previous["d"] == -run.e["dmg"],
                "unpaired hp loss",
            )
        if run.t == "hp" and not run.creature_enabled and run.e.get("dst_cid") in self.enemy_hp:
            self.enemy_hp[run.e["dst_cid"]] = run.e["hp"]
        if run.t == "energy":
            if self.energy_translation_cursor is not None:
                # Payment logs precede the play that actually spends
                # energy; every other explicit change must already have
                # a matching native write in this translated window.
                payment = None
                for future in run.logs[run.index + 1 :]:
                    if future["t"] in {"stars", "power", "power_lost", "relic_counter"}:
                        continue
                    if (
                        future["t"] == "play"
                        and not future.get("auto", False)
                        and type(future.get("cost_paid")) is int
                        and future["cost_paid"] > 0
                        and type(run.e.get("d")) is int
                        and type(run.e.get("energy")) is int
                        and run.e.get("mine", True) is True
                        and run.e.get("src") is None
                        and run.e.get("d") == -future["cost_paid"]
                        and all(run.e.get(k) == future.get(k) for k in ("act", "floor"))
                    ):
                        payment = future
                    break
                if payment is None:
                    self.energy_translation_cursor = energy_adapter.validate_source_energy_change(
                        run.state,
                        run.e,
                        start_cursor=self.energy_translation_cursor,
                    )
            self.expected_energy = run.e["energy"]
            if (
                self.unresolved_turn_energy
                and run.e.get("d", 0) > 0
                and run.state.get("energy") == self.expected_energy
            ):
                if "energy_history_version" in run.state.get("replay_evidence", {}):
                    energy_adapter.require_energy_idle(run.state)
                self.unresolved_turn_energy = False
                run.checks["post_turn_energy"] += 1
        if run.t == "turn" and run.e["side"] == "player" and "round" in run.state:
            # AfterPlayerTurnStart is recorded before relic hooks finish.
            # Validate their recorded effects before the next submitted input.
            run.inputs.pending_turn_checkpoint = True
            run.pending_flush_checkpoint = run.awaiting_flush_check
            if run.pending_flush_checkpoint and run.hand_matches():
                run.check_flush_hand()
            # A turn-reset event may precede start-of-turn powers. Keep
            # any discrepancy unresolved until an independent payment
            # event verifies the actual pre-decision energy; never force it.
            if run.recorder_version == 6 and self.expected_energy is None:
                run.check(
                    run.state.get("replay_evidence", {}).get("card_payment_version") == 1,
                    "missing native card payment evidence",
                )
                # Unknown recorded absolute energy is not a contradiction.
                # Native execution plus every actual card payment remain
                # checked; this does not prove historical absolute energy.
                self.unresolved_turn_energy = False
                run.checks["v6_turn_energy_unknown"] += 1
            else:
                self.unresolved_turn_energy = run.state["energy"] != self.expected_energy
                run.checks[
                    "deferred_turn_energy" if self.unresolved_turn_energy else "turn_energy"
                ] += 1

    def source_inventory(self, run):
        if run.t == "replay_resume":
            if "potions" not in run.e["header"]:
                run.check(
                    run.e["header"].get("replay_version", run.recorder_version) == 6,
                    "missing saved potion inventory",
                )
                # v6 omitted this snapshot. Keep the inventory derived
                # from the validated canonical prefix; the ordinary
                # native resumed checkpoint must still agree with it.
                if "potions" not in run.e:
                    run.checks["v6_resume_potion_snapshot_unavailable"] += 1
            for snapshot in (run.e["header"], run.e):
                if "potions" not in snapshot:
                    continue
                run.check(
                    isinstance(snapshot["potions"], list)
                    and all(
                        isinstance(p, dict) and ("id" not in p or isinstance(p["id"], str))
                        for p in snapshot["potions"]
                    ),
                    "invalid saved potion inventory",
                )
                recorded_potions = collections.Counter(
                    p["id"] for p in snapshot["potions"] if "id" in p
                )
                run.check(
                    recorded_potions == self.expected_potions, "saved potion inventory changed"
                )
            run.resumed_room = run.e
            self.resume_hp_updated = self.resume_gold_updated = False
        if run.t == "gold":
            if self.gold_ledger is not None:
                if (
                    run.resumed_room is not None
                    and "d" not in run.e
                    and run.e.get("src") is None
                    and run.e.get("mine", True) is True
                ):
                    # Load-time absolute snapshots carry no transaction
                    # metadata. A recorded debit/gain must still consume
                    # its own native write, even before the resumed room.
                    self.gold_ledger.source_snapshot(run.e, field="gold")
                elif run.recorder_version == 7 and run.e.get("d", 0) < 0:
                    self.gold_ledger.source_loss(run.e)
                else:
                    self.gold_ledger.source_gain(
                        run.e,
                        following_reward=run.logs[run.index + 1]
                        if run.index + 1 < len(run.logs)
                        else None,
                    )
                    if not any(
                        record["source_sequence"] == run.seq for record in self.gold_ledger.records
                    ):
                        self.deferred_gold_reward_sequence = run.logs[run.index + 1]["s"]
                self.expected_gold = self.gold_ledger.balance
            else:
                self.expected_gold = run.e["gold"]
            if run.resumed_room is not None:
                self.resume_gold_updated = True
        if run.t == "potion_got":
            self.expected_potions[run.e["id"]] += 1
        if self.gold_ledger is not None and run.t == "shop":
            self.gold_ledger.source_snapshot(run.e, field="gold")
        if self.gold_ledger is not None and run.t == "decision" and "gold_on_hand" in run.e:
            self.gold_ledger.source_snapshot(run.e)
        if run.t in ("resume", "remap", "gap", "console") or (run.t == "header" and run.index > 0):
            raise ValueError("unsupported reload/gap")
        if (
            run.t == "outcome"
            and run.e.get("decision_type") == "card_reward"
            and run.e.get("outcome") == "skip"
            and run.event_reward_scope()
        ):
            run.record_event_reward_skip(run.selection_offers.get(run.e.get("decision_id"), {}))
