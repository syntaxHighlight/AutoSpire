"""Deck rules within one replay execution attempt."""

from copy import deepcopy

import autospire.replay.evidence.deck_identity as deck_identity_adapter

from .boundaries import require_source_idle
from .restart_planning import (
    ordered_deck_bindings,
)


class DeckIdentity:
    def __init__(self, header, *, plan=None):
        self.plan = plan
        self.bindings = {}
        self.retired = frozenset()
        self.transitions = []
        self.archives = []
        self.consumed_anchors = set()
        self.snapshot = header.get("starting_deck")
        self.snapshot_sequence = header["s"]
        self.epoch = 0
        self.validated_bindings = []
        self.logged_cards = {}
        self.upgrades = {}

    def resume(self, header, sequence):
        """Retire the old identity domain before adopting resumed source ids."""
        if self.transitions:
            self.archives.append(
                {
                    "sequence": sequence,
                    "epoch": self.epoch,
                    "bindings": deepcopy(self.bindings),
                    "retired": sorted(self.retired),
                }
            )
        self.epoch += 1
        self.bindings = {}
        self.retired = frozenset()
        self.snapshot = header.get("starting_deck")
        self.snapshot_sequence = sequence

    def record_snapshot(self, cards, sequence):
        self.require_live_deck(cards)
        self.logged_cards = {card["c"]: card for card in cards}
        self.snapshot = cards
        self.snapshot_sequence = sequence

    def record_upgrade(self, event, *, combat, check):
        if not combat and self.retired:
            deck_identity_adapter.require_live_cid(event.get("c"), self.retired)
        previous = self.upgrades.get(event["c"], {"count": 0, "id": event["id"]})
        check(previous["id"] == event["id"], "upgraded instance kind mismatch")
        self.upgrades[event["c"]] = {"id": event["id"], "count": previous["count"] + 1}

    def bind_fresh(self, source, native, *, retired=frozenset()):
        """A restored run allocates fresh permanent refs; combat refs stay separate."""
        self.bindings = ordered_deck_bindings(source, native, {})
        self.retired = retired - frozenset(self.bindings)
        self.logged_cards = {card["c"]: card for card in source}

    def uses_permanent_deck_ledger(self, run):
        # In-process identity plans establish the same permanent ledger for
        # either recorder version. Combat clones continue to use cm.
        return run.recorder_version == 6 or self.plan is not None

    def bind_deck_selection(self, run):
        if (
            not self.uses_permanent_deck_ledger(run)
            or "round" in run.state
            or self.snapshot is None
        ):
            return
        self.require_live_deck(self.snapshot)
        self.bindings = ordered_deck_bindings(self.snapshot, run.cards("deck"), self.bindings)
        self.validated_bindings.append(
            {
                "sequence": run.seq,
                "snapshot_sequence": self.snapshot_sequence,
                "epoch": self.epoch,
                "cards": len(self.snapshot),
                "origin": (
                    "v6_ordered_permanent_deck_at_selection"
                    if run.recorder_version == 6
                    else "ordered_permanent_deck_at_selection"
                ),
            }
        )
        run.checks[
            "v6_ordered_deck_binding" if run.recorder_version == 6 else "ordered_deck_binding"
        ] += 1

    def deck_pick_ref(self, run, picked):
        if not self.uses_permanent_deck_ledger(run) or "round" in run.state:
            return run.cm.get(picked["c"])
        deck_identity_adapter.require_live_cid(picked["c"], self.retired)
        if self.snapshot is not None:
            run.check(
                picked["c"] in {c["c"] for c in self.snapshot},
                "picked instance absent from ordered deck",
            )
        return self.bindings.get(picked["c"])

    def remember_deck_pick(self, run, cid, ref):
        if not self.uses_permanent_deck_ledger(run) or "round" in run.state:
            return
        deck_identity_adapter.require_live_cid(cid, self.retired)
        run.check(self.bindings.get(cid, ref) == ref, "persistent deck instance changed native ref")
        run.check(
            all(old == cid or bound != ref for old, bound in self.bindings.items()),
            "persistent native deck ref changed source identity",
        )
        self.bindings[cid] = ref

    def require_live_deck(self, deck):
        if self.retired:
            for card in deck:
                deck_identity_adapter.require_live_cid(card.get("c"), self.retired)

    def consume_deck_identity(self, run, index, event):
        if self.plan is None:
            return
        chain = self.plan.chain_at(index, event)
        if not chain:
            return
        if index in self.consumed_anchors:
            # V7's map outcome can own this transaction before native entry;
            # the immutable deck row remains in its original recorder position.
            run.check(
                deck_identity_adapter.frozen(self.snapshot)
                == deck_identity_adapter.frozen(chain[-1].saved.cards),
                "consumed deck identity snapshot changed",
            )
            return
        run.check(
            self.snapshot is not None
            and deck_identity_adapter.frozen(self.snapshot)
            == deck_identity_adapter.frozen(chain[0].previous.cards),
            "deck identity chain does not begin in the active source deck domain",
        )
        run.check(
            "round" not in run.state
            and run.state["decision"] in {"map_select", "event_choice", "reward_screen", "shop"},
            "deck identity transition outside entry boundary",
        )
        if run.state["decision"] in {"reward_screen", "shop"}:
            following = run.logs[index + 1] if index + 1 < len(run.logs) else None
            deck_identity_adapter.require_pre_navigation_boundary(
                run.state, following, chain[-1].room_json
            )
        require_source_idle(run, "deck identity transition")
        run.inputs.require_input_boundary(run, ("deck_identity_transition",))
        run.inputs.checkpoint(run)
        # The default path owns only its existing consumers. Do not manufacture
        # HP/damage/energy cursors for journals without a run-wide consumer.
        # Identity conversion preserves their complete histories unchanged.
        before = deck_identity_adapter.frozen(run.state)
        evidence = run.state.get("replay_evidence", {})
        run.require_native_obligations_idle("deck identity transition")
        for key, cursor in (
            ("selections", run.selection_cursor),
            ("generated_cards", run.generated_cursor),
            ("drawn_cards", run.drawn_cursor),
            ("played_cards", run.played_cursor),
            ("spawned_enemies", run.spawned_cursor),
        ):
            if key in evidence:
                run.check(
                    type(evidence[key]) is list and cursor == len(evidence[key]),
                    "deck identity transition has unread native " + key,
                )
        nonidentity = deck_identity_adapter.frozen(
            {
                "cm": run.cm,
                "expected_hand": run.expected_hand,
                "em": run.em,
                "cursors": [
                    run.generated_cursor,
                    run.drawn_cursor,
                    run.played_cursor,
                    run.spawned_cursor,
                    run.departure_cursor,
                    run.flush_cursor,
                    run.selection_cursor,
                    run.resources.energy_translation_cursor,
                ],
                "expected_resources": [
                    run.resources.expected_hp,
                    run.resources.expected_gold,
                    run.resources.expected_energy,
                ],
            }
        )
        candidate = deck_identity_adapter.transition_candidate(
            self.plan,
            chain,
            deepcopy(run.cards("deck")),
            self.bindings,
            self.retired,
            self.epoch,
            ordered_bind=ordered_deck_bindings,
        )
        run.check(
            before == deck_identity_adapter.frozen(run.state),
            "deck identity changed native state or evidence",
        )
        run.check(
            nonidentity
            == deck_identity_adapter.frozen(
                {
                    "cm": run.cm,
                    "expected_hand": run.expected_hand,
                    "em": run.em,
                    "cursors": [
                        run.generated_cursor,
                        run.drawn_cursor,
                        run.played_cursor,
                        run.spawned_cursor,
                        run.departure_cursor,
                        run.flush_cursor,
                        run.selection_cursor,
                        run.resources.energy_translation_cursor,
                    ],
                    "expected_resources": [
                        run.resources.expected_hp,
                        run.resources.expected_gold,
                        run.resources.expected_energy,
                    ],
                }
            ),
            "deck identity changed nonidentity consumption",
        )
        self.bindings, self.retired = candidate.bindings, candidate.retired
        self.snapshot, self.epoch = candidate.snapshot, candidate.epoch
        self.snapshot_sequence = event["s"]
        self.transitions.extend(candidate.provenance)
        self.consumed_anchors.add(index)
        run.checks["in_process_permanent_deck_identity"] += len(chain)

    def source_identity(self, run):
        self.consume_deck_identity(run, run.index, run.e)
        run.t = run.e["t"]
        if (
            self.retired
            and "round" not in run.state
            and run.t in {"acquire", "remove", "upgrade", "enchant", "transform"}
        ):
            for key in ("c", "from_c", "to_c"):
                if key in run.e:
                    deck_identity_adapter.require_live_cid(run.e[key], self.retired)
        if (
            run.t == "acquire"
            and "round" not in run.state
            and (self.plan is not None or self.bindings)
        ):
            deck_identity_adapter.require_live_cid(run.e.get("c"), self.retired)
            if run.e["c"] in self.bindings:
                # SpecialCardReward may return the original removed
                # CardModel. Recorder instance IDs and native refs both
                # survive that temporary departure; it is not a newly
                # allocated permanent identity.
                run.check(
                    run.state["decision"] == "reward_screen"
                    and deck_identity_adapter.is_returned_permanent_card(
                        run.e,
                        self.snapshot,
                        self.bindings,
                        run.cards("deck"),
                        run.state["autospire"].get("rewards", []),
                    ),
                    "permanent acquisition reused known source identity",
                )
