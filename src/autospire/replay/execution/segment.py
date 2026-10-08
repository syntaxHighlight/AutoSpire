"""Chronological segment execution and explicit per-attempt state."""

import collections
import json
from contextlib import nullcontext

import autospire.replay.evidence.blocked_auto as blocked_auto_adapter
import autospire.replay.recovery.checkpoint_execution as checkpoint_execution_adapter
import autospire.replay.recovery.in_process_checkpoint as in_process_checkpoint_adapter
import autospire.replay.recovery.recovery_session as recovery_session_adapter
import autospire.replay.recovery.reward_checkpoint_execution as reward_checkpoint_execution_adapter
from autospire.game.engine import EngineClient
from autospire.game.observation import ObservationAdapter
from autospire.replay.evidence.source_ending import (
    architect_direct_proceed,
    architect_ending_dialogues,
)
from autospire.replay.evidence.v6_hp import (
    normalize_legacy_hp,
)

from .actions import InputSubmission
from .blocked_auto_tracking import BlockedAutoTracking
from .card_history import CardHistoryExecution
from .combat import CombatExecution
from .creatures import CreaturesExecution
from .deck import DeckIdentity
from .effects import EffectPotionLifecycle
from .event_navigation import EventNavigationExecution
from .navigation import NavigationExecution
from .passive import PassiveTurnLifecycle
from .passive_hp import PassiveHpLifecycle
from .potions import PotionLifecycle
from .preplay import PreplayLifecycle
from .resources import ResourceLedger
from .rest_navigation import RestNavigationExecution
from .restore import RestoreExecution
from .results import ResultsExecution
from .rewards import RewardsExecution
from .runtime import RuntimeExecution
from .samples import SampleTransaction
from .segment_start import (
    CombatRestore,
    NewRun,
    PreRoomRestore,
    RewardRestore,
    SegmentStart,
    bind_start,
)
from .terminal import TerminalExecution
from .turn_end_card_tracking import TurnEndCardTracking


class SegmentExecution(
    RuntimeExecution,
    CreaturesExecution,
    NavigationExecution,
    EventNavigationExecution,
    RestNavigationExecution,
    ResultsExecution,
    CardHistoryExecution,
    RewardsExecution,
    CombatExecution,
    RestoreExecution,
    TerminalExecution,
):
    def __init__(
        self,
        logs,
        engine,
        *,
        unlock_profile="all",
        include_noncombat=False,
        start: SegmentStart = NewRun(),
    ):
        self.logs = logs
        self.engine = engine
        self.unlock_profile = unlock_profile
        self.include_noncombat = include_noncombat
        self.start = start
        bind_start(self, start, logs)
        self.raw_logs = self.logs
        self.logs = normalize_legacy_hp(self.logs)
        self.deck = DeckIdentity(
            self.h, plan=start.identity_plan if type(start) is NewRun else None
        )
        self.resources = ResourceLedger(self.h)
        self.inputs = InputSubmission()
        self.potions = PotionLifecycle()
        self.effect_potion = EffectPotionLifecycle()
        self.passive_turn = PassiveTurnLifecycle()
        self.passive_hp = PassiveHpLifecycle()
        self.preplay = PreplayLifecycle()
        self.sample_transaction = SampleTransaction(
            start.preserved_samples
            if type(start) in {CombatRestore, RewardRestore, PreRoomRestore}
            else ()
        )
        self.terminal_death_combat_proved = False
        self.combat_finished = False
        self.current_coord = None
        self.result = {"success": False, "error": "missing terminal"}
        self.cm = {}
        self.em = {}
        self.expected_hand = []
        self.selection_offers = {}
        self.reward_offer_history = []
        self.reward_instance_epoch = 0
        self.consumed_reward_instances = set()
        self.started_rewards = {}
        self.pending_special_reward = None
        self.legacy_relic_rewards = {}
        self.normalized_relic_rewards = []
        self.started_rest = None
        self.inferred_rest = None
        self.normalized_rest = []
        self.awaiting_flush_check = False
        self.pending_flush_checkpoint = False
        self.seq = -1
        self.selection_cursor = 0
        self.played_cursor = 0
        self.generated_cursor = 0
        self.drawn_cursor = 0
        self.spawned_cursor = 0
        self.departure_cursor = 0
        self.flush_cursor = 0
        self.pending_departures = []
        self.validated_departures = []
        self.recovered_flushes = []
        self.recorded_side = None
        self.recorded_round = None
        self.turn_end_cards = TurnEndCardTracking()
        self.blocked_auto = BlockedAutoTracking()
        self.forged_damage = {}
        self.checks = collections.Counter()
        self.architect_dialogues = architect_ending_dialogues(self.logs)
        self.architect_proceeds = architect_direct_proceed(self.logs)
        self.normalized_dialogue_sequences = []
        self.normalized_navigation = []
        self.completed_event_navigation = None
        self.recovered_event_potion_spaces = []
        self.validated_event_stages = []
        self.inferred_room_depths = []

        self.recorder_version = self.h.get("replay_version")
        self.current_room = None
        self.neow_choice = None
        self.event_choice = None
        self.creature_available = False
        self.creature_enabled = False
        self.creature_ledger = None
        self.creature_ledgers = []
        self.pending_creature_combat = None
        self.seen_creature_combats = set()
        self.retired_creature_evidence = {}
        self.explicit_creature_spawn_cursor = 0
        self.resumed_room = None
        self.adapter = ObservationAdapter(game_build="24724944", ascension=self.h["ascension"])

    def run(self):
        try:
            with (
                nullcontext(self.checkpoint_client)
                if self.checkpoint_client is not None
                else EngineClient(
                    self.engine,
                    **(
                        {"allow_replay_checkpoints": True}
                        if self.checkpoint_execution is not None
                        or self.reward_checkpoint_execution is not None
                        or self.external_combat_checkpoint_context is not None
                        else {}
                    ),
                )
            ) as self.client:
                self.initialize_engine()
                for self.index, self.e in enumerate(self.logs):
                    outcome = self.consume_source()
                    if outcome is True:
                        continue
                    if outcome is False:
                        break
                    if outcome is not None:
                        return outcome
                    if self.checkpoint_execution is not None:
                        self.checkpoint_execution.resources.consume(
                            self.resource_source,
                            self.state,
                            enemies=self.em,
                            card_ref=self.cm.get(self.resource_source.get("c")),
                        )
                if self.logs:
                    self.turn_end_cards.finish_source(self, self.logs[-1])
                self.turn_end_cards.require_idle(self)
                self.passive_turn.finalize_source(self)
                self.passive_turn.require_idle(self)
                self.effect_potion.finalize_source(self)
                self.effect_potion.require_idle(self)
                self.check(self.potions.energy is None, "missing energy potion completion")
                self.check(self.potions.power is None, "missing power potion completion")
                self.check(self.preplay.pending is None, "missing preplay completion")
                self.passive_hp.require_idle(self)
                if self.checkpoint_execution is not None:
                    self.checkpoint_execution.resources.idle(self.state)
        except Exception as exc:
            self.result = {
                "success": False,
                "last_sequence": self.seq,
                "error": str(exc) or type(exc).__name__,
                "actions": self.inputs.history,
            }
        return self.finish()

    def consume_source(self):
        for consume in (
            self.before_source,
            self.restore_reward,
            self.restore_in_process,
            lambda: self.deck.source_identity(self),
            self.restore_combat,
            self.source_windows,
            self.source_navigation,
            self.source_rest,
            self.source_decisions,
            self.source_creatures,
            lambda: self.resources.source_resources(self),
            lambda: self.resources.source_inventory(self),
        ):
            outcome = consume()
            if outcome is not None:
                return outcome
        return self.dispatch_source()

    def initialize_engine(self):
        if self.in_process_checkpoint_epoch is not None:
            execution = self.in_process_checkpoint_execution
            self.check(
                execution is not None
                and execution.lifecycle.epoch is self.in_process_checkpoint_epoch
                and execution.lifecycle.client is self.client,
                "foreign in-process checkpoint epoch/client",
            )
            self.state = self.client.current
            self.check(
                self.in_process_checkpoint_epoch.state_json
                == in_process_checkpoint_adapter.frozen(self.state),
                "in-process restored frame changed",
            )
            seed = json.loads(self.in_process_checkpoint_epoch.resources_json)
            self.resources.seed_saved(seed)
            self.current_coord = self.in_process_checkpoint_epoch.coordinate
            self.deck.bind_fresh(
                self.h["starting_deck"], self.cards("deck"), retired=execution.retired_source_ids
            )
            self.checks["in_process_fresh_deck_binding"] += 1
        elif self.reward_checkpoint_epoch is not None:
            execution = self.reward_checkpoint_execution
            self.check(
                execution is not None
                and execution.client is self.client
                and execution.epoch is self.reward_checkpoint_epoch,
                "foreign reward checkpoint epoch or client",
            )
            self.state = self.client.current
            self.check(
                blocked_auto_adapter._same(
                    self.state, self.reward_checkpoint_epoch.validation.ready_state
                ),
                "reward checkpoint fresh frame changed",
            )
            seed = json.loads(self.reward_checkpoint_epoch.resources_json)
            self.resources.seed_saved(seed)
            self.check(
                self.resources.expected_potions
                == collections.Counter(
                    p["kind"].split(".", 1)[1] for p in self.state["autospire"]["potions"]
                ),
                "reward checkpoint fresh potion seed mismatch",
            )
            cap = self.reward_checkpoint_epoch.validation.saved.capture
            self.current_coord = f"{cap.coordinate[0]},{cap.coordinate[1]}"
            self.current_room = execution.plan.original_room
            self.deck.bind_fresh(self.h["starting_deck"], self.cards("deck"))
            self.checks["reward_checkpoint_fresh_deck_binding"] += 1
        elif self.checkpoint_epoch is not None:
            self.check(
                self.checkpoint_execution is not None
                and self.checkpoint_execution.client is self.client
                and any(seed is self.checkpoint_epoch for seed in self.checkpoint_execution.epochs),
                "foreign checkpoint epoch or client",
            )
            self.state = self.client.current
            seed = json.loads(self.checkpoint_epoch.resources_json)
            self.check(
                all(
                    type(self.state["player"].get(k)) is int and self.state["player"][k] == seed[n]
                    for k, n in (("hp", "current_hp"), ("max_hp", "max_hp"), ("gold", "gold"))
                ),
                "checkpoint fresh resource seed mismatch",
            )
            self.resources.seed_saved(seed, allow_missing_potion_id=True)
            self.check(
                self.resources.expected_potions
                == collections.Counter(
                    p["kind"].split(".", 1)[1] for p in self.state["autospire"]["potions"]
                ),
                "checkpoint fresh potion seed mismatch",
            )
            cap = self.checkpoint_epoch.validation.saved.capture
            self.current_coord = f"{cap.coordinate[0]},{cap.coordinate[1]}"
            self.deck.logged_cards = {card["c"]: card for card in self.h["starting_deck"]}
        else:
            self.state = self.client.request(
                {
                    "cmd": "start_run",
                    "character": self.h["character"].title(),
                    "ascension": self.h["ascension"],
                    "seed": self.h["seed"],
                    "replay_evidence": True,
                    **(
                        {"replay_checkpoints": True}
                        if self.checkpoint_execution is not None
                        else {}
                    ),
                    **(
                        {"replay_checkpoints": True, "replay_reward_checkpoints": True}
                        if self.reward_checkpoint_execution is not None
                        or self.external_combat_checkpoint_context is not None
                        else {}
                    ),
                    **(
                        {"unlock_profile": self.unlock_profile}
                        if self.unlock_profile != "all"
                        else {}
                    ),
                    **(
                        {"first_act": first_act}
                        if (
                            first_act := self.h.get("replay_first_act")
                            or next(
                                (
                                    event.get("name")
                                    for event in self.logs
                                    if event["t"] == "act" and event.get("act") == 1
                                ),
                                None,
                            )
                        )
                        is not None
                        else {}
                    ),
                }
            )
        if self.checkpoint_execution is not None:
            self.checkpoint_execution.client = self.client
            self.checkpoint_execution.resources = checkpoint_execution_adapter.ResourceConsumption(
                self.state,
                player_kind="CHARACTER." + self.h["character"],
                startup=self.checkpoint_execution.prove_startup(self.state)
                if self.checkpoint_epoch is None
                else None,
            )
        if self.reward_checkpoint_execution is not None and self.reward_checkpoint_epoch is None:
            self.reward_checkpoint_execution.observe_start(self.state, self.client)
        if self.external_combat_checkpoint_context is not None:
            context = self.external_combat_checkpoint_context
            handoff = None
            if self.reward_checkpoint_epoch is not None:
                handoff = recovery_session_adapter.RecoveryHandoff.reward(
                    self.reward_checkpoint_execution
                )
            elif self.in_process_checkpoint_epoch is not None:
                handoff = recovery_session_adapter.RecoveryHandoff.combat(
                    self.in_process_checkpoint_execution,
                    completed_combats=context.completed_combats,
                )
            elif self.reward_checkpoint_execution is None:
                handoff = recovery_session_adapter.RecoveryHandoff(
                    context.raw,
                    context.build_sha256,
                    self.client,
                    recovery_session_adapter.frozen(self.state),
                    None,
                    (),
                    self.raw_logs[0]["s"],
                )
            if handoff is not None:
                # Seed the preceding epoch above, then arm its successor.
                # The source loop retains this segment's chronological start.
                successor = context.next_owner(self.client, handoff)
                if successor is not None:
                    if isinstance(
                        successor, reward_checkpoint_execution_adapter.RewardCheckpointExecution
                    ):
                        self.reward_checkpoint_execution = successor
                        self.in_process_checkpoint_execution = None
                    else:
                        self.in_process_checkpoint_execution = successor
                        self.in_process_checkpoint_epoch = None
                        self.reward_checkpoint_execution = None
        elif self.reward_checkpoint_epoch is not None and self.reward_checkpoint_chain is not None:
            self.reward_checkpoint_execution = self.reward_checkpoint_chain.advance(
                self.reward_checkpoint_execution, self.client
            )
        creature_version = self.state.get("replay_evidence", {}).get("creature_history_version")
        self.creature_available = type(creature_version) is int and creature_version in {1, 2, 3}
        self.creature_enabled = self.recorder_version == 6 and self.creature_available
        self.observe_creatures()
        self.turn_end_cards.observe(self)
        self.blocked_auto.observe(self)
        self.resources.observe_start(self)


def _convert_segment(
    logs,
    engine,
    *,
    unlock_profile="all",
    include_noncombat=False,
    start: SegmentStart = NewRun(),
):
    return SegmentExecution(
        logs,
        engine,
        unlock_profile=unlock_profile,
        include_noncombat=include_noncombat,
        start=start,
    ).run()
