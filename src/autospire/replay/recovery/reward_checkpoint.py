"""Pure assertions for the owned pre-finished reward save and ready phases.

These immutable records are not EntryProofs, acknowledgements of source callbacks,
or permission to detach/skip an abandoned reward branch. The execution layer owns
the original prefix, actual branch inputs, existing FIFO/pending checks, same-client
restore and epoch adoption. No function sets state or computes a consumer cursor.
Native fields absent from source (full RNG words, bags, odds, profile, card props,
v6 potions) are retained, never reconstructed or claimed source-verified. Native
save_sha256 is an opaque identity: the projection is not the original save bytes.
"""

import json
import re
from dataclasses import dataclass
from typing import Any, cast

from autospire.replay.recovery.recovery_session import RecoveryHandoff
from autospire.replay.recovery.remap_candidates import enumerate_remap_candidates
from autospire.replay.recovery.reward_restart_plan import RewardRestartPlan, plan_reward_restart
from autospire.replay.recovery.saved_snapshot import (
    SavedSourceSnapshotProof,
    _amount,
    _dict,
    _int,
    _json,
    _kind,
    _list,
    _str,
    prove_saved_source_snapshot,
    validate_saved_projection,
)

_SHA = re.compile(r"[0-9a-f]{64}\Z")
_CAPTURE = frozenset({
    "id", "epoch", "capture_action_ordinal", "save_generation", "stage", "build_sha256",
    "save_sha256", "schema_version", "act", "floor", "act_floor", "coord", "point_type",
    "entry_room_kind", "entry_room_depth", "entry_act", "entry_floor", "entry_act_floor",
    "saved_projection", "capture_kind", "run_ref", "room_ref", "combat_ref", "player_ref",
    "player_creature_ref", "player_kind", "original_ending_completed", "original_save_completed",
})
_READY = frozenset({
    "stage", "reward_set_ref", "player_ref", "player_creature_ref", "player_kind", "run_ref",
    "room_ref", "ready", "offer_input_wait_completed", "original_offer_completed",
    "original_offer_ref", "reward_refs",
})


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError("reward checkpoint: " + message)


def _sha(value: object, label: str) -> str:
    result = _str(value, label)
    _require(_SHA.fullmatch(result) is not None, label + " SHA256")
    return result


def _pending_gate(evidence: dict[str, Any]) -> None:
    for key in ("pending_energy_sets", "pending_turn_end_cards", "pending_blocked_auto",
                "pending_creature_death_transitions"):
        _require(_list(evidence.get(key), key) == [], "native pending " + key)
    _require("pending_selection_cause" in evidence
             and evidence["pending_selection_cause"] is None, "pending selection cause")


def _object_refs(value: object) -> set[str]:
    """Collect observed native object identities, across object kinds and histories."""
    refs: set[str] = set()
    if type(value) is dict:
        for key, child in value.items():
            if (key == "ref" or key.endswith("_ref")) and type(child) is str and child:
                refs.add(child)
            elif key.endswith("_refs") and type(child) is list:
                refs.update(item for item in child if type(item) is str and item)
            refs.update(_object_refs(child))
    elif type(value) is list:
        for child in value:
            refs.update(_object_refs(child))
    return refs


@dataclass(frozen=True, slots=True)
class RewardCheckpointCapture:
    """Owned descriptor; original prefix/branch still need execution proof.

    action_ordinal is native session capture ordinal (shared map/finished-save
    counter), NOT the count of all game actions. Equality to a caller-supplied
    observed value does not independently prove the triggering action's cause.
    """

    checkpoint_id: str
    epoch: int
    action_ordinal: int
    save_generation: int
    build_sha256: str
    save_sha256: str
    act: int
    floor: int
    act_floor: int
    coordinate: tuple[int, int]
    encounter: str
    player_ref: str
    player_creature_ref: str
    player_kind: str
    run_ref: str
    room_ref: str
    combat_ref: str
    metadata_json: str

    @property
    def metadata(self) -> dict[str, Any]:
        return cast(dict[str, Any], json.loads(self.metadata_json))

    @property
    def saved_projection(self) -> dict[str, Any]:
        return cast(dict[str, Any], self.metadata["saved_projection"])


@dataclass(frozen=True, slots=True)
class SavedRewardCheckpointValidation:
    """Source saved assertions; does not validate abandoned branch execution."""

    capture: RewardCheckpointCapture
    plan: RewardRestartPlan
    original_state_json: str
    snapshot: SavedSourceSnapshotProof
    original_card_reward_ref: str

    @property
    def source_lineage_audit(self) -> dict[str, Any]:
        """Old lineage hypotheses never select or reorder the saved native deck."""
        return _source_lineage(self.plan)

    @property
    def original_state(self) -> dict[str, Any]:
        return cast(dict[str, Any], json.loads(self.original_state_json))

    @property
    def saved_player(self) -> dict[str, Any]:
        return cast(dict[str, Any], self.capture.saved_projection["players"][0])


@dataclass(frozen=True, slots=True)
class ReadyRewardCheckpointValidation:
    """Fresh owned reward input wait; resumed source callbacks remain unconsumed."""

    saved: SavedRewardCheckpointValidation
    epoch: int
    revision: str
    player_ref: str
    player_creature_ref: str
    player_kind: str
    run_ref: str
    room_ref: str
    reward_set_ref: str
    original_offer_ref: str
    reward_refs: tuple[str, ...]
    card_reward_ref: str
    receipt_json: str
    ready_state_json: str

    @property
    def receipt(self) -> dict[str, Any]:
        return cast(dict[str, Any], json.loads(self.receipt_json))

    @property
    def ready_projection(self) -> dict[str, Any]:
        return cast(dict[str, Any], self.receipt["reward_ready_projection"])

    @property
    def ready_state(self) -> dict[str, Any]:
        return cast(dict[str, Any], json.loads(self.ready_state_json))


def validate_reward_checkpoint_capture(
    evidence: object, *, expected_build_sha256: str, expected_capture_action_ordinal: int,
) -> RewardCheckpointCapture:
    """Parse v2 capture at the caller's observed native capture ordinal.

    The caller binds its appearance to the real combat-ending input separately;
    len(action_history) and old v1 map-action counting are not substitutes.
    """
    ev = _dict(evidence, "evidence")
    _require(_int(ev.get("checkpoint_version"), "capability") == 2, "unsupported capability")
    row = _dict(ev.get("checkpoint"), "capture")
    _require(row.keys() == _CAPTURE, "missing or unsupported capture fields")
    _require(row["stage"] == "pre_finished_combat"
             and row["capture_kind"] == "EndCombatInternal.MarkPreFinished.SaveRun",
             "unsupported capture stage/caller")
    _require(row["original_ending_completed"] is True and row["original_save_completed"] is True,
             "unfinished original native tasks")
    epoch, generation = _int(row["epoch"], "epoch", 1), _int(row["save_generation"], "generation", 1)
    _require(_int(ev.get("checkpoint_epoch"), "current epoch", 1) == epoch
             and _int(ev.get("checkpoint_save_generation"), "current generation", 1) == generation,
             "stale capture epoch/generation")
    action = _int(row["capture_action_ordinal"], "capture action", 1)
    _require(action == _int(expected_capture_action_ordinal, "expected action", 1),
             "capture action mismatch")
    build = _sha(row["build_sha256"], "build")
    _require(build == _sha(expected_build_sha256, "expected build"), "build mismatch")
    _require(_int(row["schema_version"], "schema") == 20
             and _int(row["entry_room_depth"], "depth", 1) == 1, "unsupported schema/depth")
    act, floor, local = (_int(row[k], k, 1) for k in ("act", "floor", "act_floor"))
    _require(act <= 3 and local <= floor and all(_int(row[k], k, 1) == value for k, value in
             (("entry_act", act), ("entry_floor", floor), ("entry_act_floor", local))),
             "capture location mismatch")
    coord = _dict(row["coord"], "coordinate")
    _require(coord.keys() == {"col", "row"}, "coordinate fields")
    col, cr = _int(coord["col"], "column"), _int(coord["row"], "row")
    _require(col <= 255 and cr <= 255 and cr + 1 == local, "coordinate/act-floor mismatch")
    _require(row["point_type"] in ("Monster", "Elite", "Unknown"), "unsupported point type")
    encounter = _kind(row["entry_room_kind"], "ENCOUNTER")
    refs = tuple(_str(row[k], k) for k in
                 ("player_ref", "player_creature_ref", "run_ref", "room_ref", "combat_ref"))
    _require(len(set(refs)) == len(refs), "aliased capture object domains")
    kind = _kind(row["player_kind"], "CHARACTER")
    saved, player = validate_saved_projection(row["saved_projection"])
    room = _dict(saved.get("pre_finished_room"), "pre-finished room")
    _require(room.keys() == {"encounter_id", "event_id", "is_pre_finished", "parent_event_id",
                            "reward_proportion", "room_type", "should_resume_parent_event"}
             and room["is_pre_finished"] is True and room["encounter_id"] == encounter
             and room["event_id"] is None and room["parent_event_id"] is None
             and type(room["should_resume_parent_event"]) is bool
             and type(room["reward_proportion"]) in (int, float)
             and room["reward_proportion"] == 1
             and room["room_type"] in ("monster", "elite"), "unsupported finished room")
    _require(row["point_type"] == "Unknown" or room["room_type"] == row["point_type"].lower(),
             "finished room type mismatch")
    visited = _list(saved.get("visited_map_coords"), "visited coordinates")
    _require(bool(visited) and _json(visited[-1]) == _json(coord)
             and _int(saved["current_act_index"], "saved act") + 1 == act
             and player["character_id"] == kind, "saved capture domain mismatch")
    return RewardCheckpointCapture(_str(row["id"], "checkpoint id"), epoch, action, generation,
                                   build, _sha(row["save_sha256"], "save"), act, floor, local,
                                   (col, cr), encounter, refs[0], refs[1], kind, refs[2], refs[3],
                                   refs[4], _json(row))


def _reward_state(state: object, capture: RewardCheckpointCapture) -> tuple[dict[str, Any], dict[str, Any]]:
    s = _dict(state, "state")
    _require(s.get("type") == "decision" and s.get("decision") == "reward_screen",
             "not reward input phase")
    context = _dict(s.get("context"), "context")
    _require(_int(context.get("act"), "state act", 1) == capture.act
             and _int(context.get("floor"), "state act floor", 1) == capture.act_floor
             and context.get("room_type") == capture.saved_projection["pre_finished_room"]["room_type"].capitalize(),
             "reward state location mismatch")
    obs = _dict(s.get("autospire"), "observation")
    _require(obs.get("character") == capture.player_kind, "observation character mismatch")
    _str(obs.get("revision"), "revision")
    return s, obs


def _original_domain(evidence: dict[str, Any], capture: RewardCheckpointCapture) -> str:
    _require(evidence.get("energy_player_ref") == capture.player_creature_ref,
             "original player/Creature domain mismatch")
    _require(evidence.get("creature_combat_ref") == capture.combat_ref
             and evidence.get("energy_combat_ref") == capture.combat_ref
             and evidence.get("potion_use_owner_ref") == capture.player_ref
             and evidence.get("potion_use_player_ref") == capture.player_creature_ref
             and evidence.get("potion_use_run_ref") == capture.run_ref,
             "original native domain mismatch")
    return _str(evidence.get("energy_pcs_ref"), "original PCS ref")


def _offer(state: dict[str, Any], source: dict[str, Any], *, legacy: bool) -> str:
    """Require represented ordered source options and a real selectable card reward."""
    obs = _dict(state.get("autospire"), "observation")
    ev = _dict(state.get("replay_evidence"), "evidence")
    expected = []
    for i, value in enumerate(_list(source.get("options"), "source options")):
        o = _dict(value, "source option")
        _require(o.keys() == {"option_index", "option_kind", "option_id", "instance_id", "up",
                             "presented", "selectable"}, "unsupported source offer attributes")
        _require(_int(o["option_index"], "option index") == i and o["option_kind"] == "card"
                 and o["presented"] is True and o["selectable"] is True,
                 "unsupported source availability")
        _int(o["instance_id"], "source option CID", 1)
        expected.append({"kind": _kind("CARD." + _str(o["option_id"], "option kind"), "CARD"),
                         "upgrade": _int(o["up"], "option upgrade")})
    _require(source.get("decline_available") is True and source.get("can_reroll") is False,
             "unsupported source reward controls")
    offers = _list(ev.get("reward_offers"), "private card offers")
    _require(len(offers) == 1, "ambiguous card offer")
    offer = _dict(offers[0], "private card offer")
    actual = []
    for value in _list(offer.get("cards"), "offer cards"):
        card = _dict(value, "offer card")
        _require(card.keys() == {"kind", "upgrade"}, "unsupported native offer attributes")
        actual.append({"kind": _kind(card["kind"], "CARD"),
                       "upgrade": _int(card["upgrade"], "native offer upgrade")})
    _require(_json(actual) == _json(expected), "source reward offer mismatch")
    ref = _str(offer.get("ref"), "card reward ref")
    rewards = [_dict(x, "reward") for x in _list(obs.get("rewards"), "rewards")]
    matched = [x for x in rewards if x.get("ref") == ref]
    _require(len(matched) == 1 and matched[0].get("kind") == "card"
             and matched[0].get("reward_type") == "card" and matched[0].get("enabled") is True,
             "card reward not selectable")
    index = _int(matched[0].get("index"), "reward index")
    _require(index < len(rewards) and rewards[index] == matched[0], "reward index mismatch")
    for action in (("take_reward", "skip_reward") if legacy else ("take_reward",)):
        expected_command = {"cmd": "action", "action": action, "args": {"reward_index": index}}
        _require(any(_json(_dict(x, "legal action").get("command")) == _json(expected_command)
                     and x.get("tokens") == [action, ref]
                     for x in _list(obs.get("legal_actions"), "legal actions")),
                 "missing legal reward control")
    if not legacy:
        # Genuine RewardsSet.Offer routes decline through leave_rewards here;
        # the individual card-select prompt has not been entered or certified.
        _require(any(_json(_dict(x, "legal action").get("command"))
                     == _json({"cmd": "action", "action": "leave_rewards", "args": {}})
                     and x.get("tokens") == ["leave_rewards"]
                     for x in _list(obs.get("legal_actions"), "legal actions")),
                 "missing native reward leave control")
    return ref


def _source_lineage(plan: RewardRestartPlan) -> dict[str, Any]:
    remap = plan.row(plan.remap_index)
    if plan.saved_header["replay_version"] != 7:
        return {"mode": "legacy_source_plan", "exact": remap["exact"]}
    if remap.get("exact") is True:
        pairs = []
        for pair in _list(remap.get("cards"), "source remap cards"):
            mapping = _dict(pair, "source remap pair")
            _require(mapping.keys() == {"from", "to"}, "unsupported source remap attributes")
            pairs.append((_int(mapping["from"], "old source CID", 1),
                          _int(mapping["to"], "new source CID", 1)))
        _require(len(pairs) == len(plan.card_mapping)
                 and len(set(pairs)) == len(pairs)
                 and set(pairs) == set(plan.card_mapping)
                 and remap.get("ambiguous", 0) == 0,
                 "v7 requires complete unambiguous source remap")
        return {"mode": "explicit_lineage", "exact": True,
                "physical_lineage_unresolved": False, "candidate_count": 1}
    _require(remap.get("exact") is False, "missing source remap precision")
    candidates = enumerate_remap_candidates(
        plan.row(plan.entry_deck_index)["cards"], plan.saved_header["starting_deck"],
        remap.get("cards"), max_candidates=64)
    _require(tuple(sorted(plan.card_mapping)) in candidates.mappings,
             "saved deck order contradicts explicit source lineage")
    # All old-lineage possibilities are retained, but none feeds RewardEpoch.
    # The saved/ready validators below independently check the one owned save;
    # continuation rebuilds new CIDs from saved header order, with fresh refs.
    return {"mode": "saved_epoch_rebind", "exact": False,
            "physical_lineage_unresolved": True, "candidate_count": candidates.candidate_count,
            "candidate_budget": 64, "candidates": candidates.mappings,
            "selected_candidate": None, "native_permutation_searches": 0,
            "continuation_binding": "saved_header_order_to_restored_native_deck"}


def validate_saved_reward_checkpoint(
    plan: RewardRestartPlan, raw_source: bytes, state: object, *, expected_build_sha256: str,
    expected_capture_action_ordinal: int,
    prior_ready: ReadyRewardCheckpointValidation | RecoveryHandoff | None = None,
) -> SavedRewardCheckpointValidation:
    """Bind a full raw source plan to original ready state and immutable native save.

    v6 potion omission is unknown; native inventory remains preserved. Properties
    not emitted by v6 are not inferred from saved-deck equality. No skipped branch
    or resumed callbacks are certified by this record.
    """
    _require(type(plan) is RewardRestartPlan, "missing source plan")
    plan.require_source(raw_source)
    rebuilt = plan_reward_restart(raw_source, source_sha256=plan.source_sha256,
                                  resume_sequence=plan.resume_index,
                                  listed_build=plan.listed_build,
                                  allow_unknown_environment=plan.environment == "unknown")
    _require(rebuilt == plan, "source plan metadata changed")
    h, resume, room = plan.saved_header, plan.resume, plan.original_room
    version = _int(h.get("replay_version"), "recorder version")
    _require(version in (6, 7), "unsupported recorder version")
    header_fields = {
        "t", "s", "ms", "floor", "act", "replay_version", "run_schema_version", "seed",
        "build_id", "build_id_full", "mod_version", "character", "ascension", "starting_max_hp",
        "game_mode", "modifiers", "start_time", "platform_type", "player_count", "reloads",
        "starting_deck", "starting_relics", "rng_state", "mods", "potions",
    }
    resume_fields = {
        "t", "s", "ms", "floor", "act", "reloads", "combat_id", "wall_clock", "run_time",
        "hp", "gold", "deck_size", "rng_state", "potions",
    }
    if version == 7:
        header_fields.update({"relics", "harmony_owners", "full_console"})
        resume_fields.add("relics")
    _require(not h.keys() - header_fields and not resume.keys() - resume_fields,
             "unsupported source saved snapshot fields")
    _require(h.get("build_id") == "v0.111.0"
             and h.get("build_id_full") == "v0.111.0+41cef1ea"
             and _int(h.get("run_schema_version"), "source schema") == 9
             and _int(h.get("player_count"), "source player count", 1) == 1,
             "unsupported source build/schema/player count")
    if version == 6 and "mods" in h:
        _require(_list(h["mods"], "source mods") == [], "declared source mods unsupported")
    if version == 7:
        _source_lineage(plan)
        # Full-source admission already rejects gameplay declarations and console
        # events. Non-gameplay is the uploader's declaration, not proof of absent
        # hooks. These fields describe that declaration, never native save state.
        for mod in _list(h.get("mods"), "source mods"):
            m = _dict(mod, "source mod")
            _require(m.keys() == {"id", "version", "affects_gameplay", "source"}
                     and m["affects_gameplay"] is False, "unsupported source mod metadata")
            for key in ("id", "version", "source"):
                _str(m[key], "source mod " + key)
        if "harmony_owners" in h:
            for owner in _list(h["harmony_owners"], "source harmony owners"):
                _str(owner, "source harmony owner")
        if "full_console" in h:
            _require(type(h["full_console"]) is bool, "source console metadata boolean")
        _require(plan.potions is not None and "potions" in h and "potions" in resume,
                 "v7 missing saved potion inventory")
        for potion in cast(list[dict[str, Any]], plan.potions):
            _require(potion.keys() in ({"slot"}, {"slot", "id"}),
                     "unsupported source potion attributes")
    for row, keys in ((h, ("ms", "start_time")), (resume, ("ms", "wall_clock", "run_time"))):
        for key in keys:
            if key in row:
                _int(row[key], "source " + key)
    cap = validate_reward_checkpoint_capture(_dict(state, "state").get("replay_evidence"),
                                            expected_build_sha256=expected_build_sha256,
                                            expected_capture_action_ordinal=expected_capture_action_ordinal)
    s, _ = _reward_state(state, cap)
    ev = _dict(s["replay_evidence"], "evidence")
    _pending_gate(ev)
    _original_domain(ev, cap)
    _require(ev.get("reward_checkpoint_ready") is None, "original capture is not legacy reward view")
    if prior_ready is None:
        _require(ev.get("restored_checkpoint") is None, "original capture is not legacy reward view")
    elif isinstance(prior_ready, RecoveryHandoff):
        previous = prior_ready.capture
        _require(previous is not None, "prior session lacks owned capture")
        assert previous is not None
        domain = prior_ready.state["replay_evidence"]
        _require(prior_ready.source_sha256 == plan.source_sha256
                 and plan.earlier_resume_indices == prior_ready.resume_indices
                 and previous["build_sha256"] == cap.build_sha256
                 and _json(ev.get("restored_checkpoint")) == _json(prior_ready.receipt)
                 and cap.epoch == domain["checkpoint_epoch"]
                 and cap.checkpoint_id != previous["id"]
                 and cap.action_ordinal > previous["capture_action_ordinal"]
                 and cap.save_generation >= previous["save_generation"]
                 and (cap.player_ref, cap.player_creature_ref, cap.run_ref)
                 == (domain["potion_use_owner_ref"], domain["energy_player_ref"], domain["potion_use_run_ref"]),
                 "historical session receipt or prior restored domain changed")
    else:
        _require(type(prior_ready) is ReadyRewardCheckpointValidation, "missing prior ready validation")
        assert isinstance(prior_ready, ReadyRewardCheckpointValidation)
        prior = prior_ready.saved
        _require(prior.plan.source_sha256 == plan.source_sha256
                 and plan.earlier_resume_indices == (*prior.plan.earlier_resume_indices, prior.plan.resume_index)
                 and prior.capture.build_sha256 == cap.build_sha256
                 and _json(ev.get("restored_checkpoint")) == _json(prior_ready.receipt)
                 and cap.epoch == prior_ready.epoch
                 and cap.checkpoint_id != prior.capture.checkpoint_id
                 and cap.action_ordinal > prior.capture.action_ordinal
                 and cap.save_generation >= prior.capture.save_generation
                 and (cap.player_ref, cap.player_creature_ref, cap.run_ref)
                 == (prior_ready.player_ref, prior_ready.player_creature_ref, prior_ready.run_ref),
                 "historical reward receipt or prior ready domain changed")
    for row in (h, resume, room, plan.old_offer, plan.new_offer, plan.completed_combat_end):
        _require(_int(row.get("act"), "source act", 1) == cap.act
                 and _int(row.get("floor"), "source floor", 1) == cap.floor,
                 "source saved location mismatch")
    _require(room["coord"] == f"{cap.coordinate[0]},{cap.coordinate[1]}"
             and "ENCOUNTER." + room["id"] == cap.encounter, "source room mismatch")
    maps = [plan.row(i) for i in range(plan.original_room_index)
            if plan.row(i).get("t") == "map" and plan.row(i).get("act") == cap.act]
    _require(bool(maps), "missing original source map")
    points = [_dict(x, "source map point") for x in _list(maps[-1].get("nodes"), "map nodes")
              if _dict(x, "source map point").get("coord") == room["coord"]]
    _require(len(points) == 1 and points[0]["kind"].capitalize() == cap.metadata["point_type"],
             "source map point type mismatch")
    proof = prove_saved_source_snapshot(
        h, resume, plan.saved_deck["cards"], cap.saved_projection,
        version=version, source_potions=plan.potions,
    )
    ref = _offer(s, plan.old_offer, legacy=True)
    return SavedRewardCheckpointValidation(cap, plan, _json(s), proof, ref)


def validate_restored_reward_checkpoint(
    validation: SavedRewardCheckpointValidation, before: object, after: object,
) -> ReadyRewardCheckpointValidation:
    """Validate immutable receipt/fresh owned ready offer, not branch consumption.

    `before` may reflect real abandoned reward actions; those are proven by the
    execution layer, not waived here. Native pending arrays are checked as gates;
    this does not claim global FIFO ownership of their corresponding histories.
    """
    _require(type(validation) is SavedRewardCheckpointValidation, "missing saved validation")
    cap = validation.capture
    old, oldobs = _reward_state(before, cap)
    oldev = _dict(old.get("replay_evidence"), "before evidence")
    checked = validate_reward_checkpoint_capture(oldev, expected_build_sha256=cap.build_sha256,
                                                expected_capture_action_ordinal=cap.action_ordinal)
    _require(checked == cap and oldev.get("energy_player_ref") == cap.player_creature_ref,
             "capture or old actor changed before restore")
    original = validation.original_state
    _require(_original_domain(oldev, cap)
             == _original_domain(_dict(original.get("replay_evidence"), "entry evidence"), cap),
             "original PCS changed before restore")
    old_refs = _object_refs(original) | _object_refs(old)
    _require(oldev.get("reward_checkpoint_ready") is None, "cannot detach a live native Offer")
    s, obs = _reward_state(after, cap)
    ev = _dict(s.get("replay_evidence"), "restored evidence")
    _require(_int(ev.get("checkpoint_version"), "restored capability") == 2
             and _int(ev.get("checkpoint_epoch"), "new epoch", 1) == cap.epoch + 1
             and ev.get("checkpoint", "missing") is None
             and _int(ev.get("checkpoint_save_generation"), "new generation", 1)
             >= cap.save_generation, "restored capability/epoch/generation mismatch")
    receipt = _dict(ev.get("restored_checkpoint"), "receipt")
    _require(receipt.keys() == {"id", "save_sha256", "old_epoch", "epoch", "stage",
                              "saved_projection", "reward_ready_projection", "native_reload_count"},
             "receipt fields")
    _require(receipt["id"] == cap.checkpoint_id and receipt["save_sha256"] == cap.save_sha256
             and receipt["stage"] == "pre_finished_combat"
             and _int(receipt["old_epoch"], "old receipt epoch", 1) == cap.epoch
             and _int(receipt["epoch"], "receipt epoch", 1) == cap.epoch + 1
             and _int(receipt["native_reload_count"], "native reload count", 1)
             == validation.snapshot.expected_reload_count, "receipt identity/epoch mismatch")
    _require(_json(receipt["saved_projection"]) == _json(cap.saved_projection),
             "restored saved projection changed")
    ready = _dict(ev.get("reward_checkpoint_ready"), "owned reward readiness")
    _require(ready.keys() == _READY and ready["stage"] == "owned_reward_input_wait"
             and ready["ready"] is True and ready["original_offer_completed"] is False
             and ready["offer_input_wait_completed"] is False, "not original owned Offer input wait")
    names = ("player_ref", "player_creature_ref", "run_ref", "room_ref", "reward_set_ref",
             "original_offer_ref")
    refs = tuple(_str(ready[n], n) for n in names)
    _require(len(set(refs)) == len(refs)
             and not set(refs) & old_refs, "reused or aliased restored domain")
    _require(ready["player_kind"] == cap.player_kind and obs["revision"] != oldobs["revision"]
             and ev.get("energy_player_ref") == refs[1]
             and ev.get("potion_use_owner_ref") == refs[0]
             and ev.get("potion_use_player_ref") == refs[1]
             and ev.get("potion_use_run_ref") == refs[2], "restored actor domain mismatch")
    for evidence in (oldev, ev):
        _pending_gate(evidence)
    saved, savedplayer = validate_saved_projection(cap.saved_projection)
    projection, p = validate_saved_projection(receipt["reward_ready_projection"])
    _require(_int(projection["num_reloads"], "ready reloads") == validation.snapshot.expected_reload_count,
             "ready reload mismatch")
    for key in ("character_id", "current_hp", "max_hp", "gold", "deck", "relics", "potions",
                "max_potion_slot_count", "max_energy", "unlock_state"):
        _require(_json(p.get(key)) == _json(savedplayer.get(key)),
                 "unsupported ready resource/profile change: " + key)
    for key in ("ascension", "game_mode", "modifiers", "current_act_index", "visited_map_coords",
                "pre_finished_room"):
        _require(_json(projection.get(key)) == _json(saved.get(key)), "ready domain changed: " + key)
    _require(projection["rng"]["seed"] == saved["rng"]["seed"], "ready seed changed")
    rawplayer = _dict(s.get("player"), "public player")
    for source_key, native_key in (("hp", "current_hp"), ("max_hp", "max_hp"), ("gold", "gold")):
        _require(_int(rawplayer.get(source_key), source_key) == p[native_key],
                 "ready public resources mismatch")
    _require(_int(rawplayer.get("deck_size"), "public deck size") == len(p["deck"]),
             "ready public deck size mismatch")
    visible_cards = [_dict(x, "visible card") for x in _list(obs.get("cards"), "cards")
                     if _dict(x, "visible card").get("zone") == "deck"]
    _require(len(visible_cards) == len(p["deck"]), "ready visible deck size mismatch")
    for actual, native in zip(visible_cards, p["deck"]):
        _require(actual.get("kind") == native["id"]
                 and _int(actual.get("upgrade"), "visible upgrade")
                 == _int(native.get("current_upgrade_level", 0), "native upgrade"),
                 "ready visible deck mismatch")
        _str(actual.get("ref"), "visible card ref")
        en = native.get("enchantment")
        if en is None:
            _require(actual.get("enchantment") is None, "visible enchantment mismatch")
        else:
            a = _dict(actual.get("enchantment"), "visible enchantment")
            _require(a.get("kind") == en["id"]
                     and _amount(a.get("amount")) == _amount(en["amount"]),
                     "visible enchantment mismatch")
    card_refs = [_str(x.get("ref"), "visible card ref") for x in visible_cards]
    _require(len(set(card_refs)) == len(card_refs)
             and not set(card_refs) & old_refs,
             "reused or duplicate restored deck instance")
    _require([x.get("kind") for x in _list(obs.get("relics"), "visible relics")]
             == [x["id"] for x in p["relics"]], "ready visible relics mismatch")
    _require([(_int(x.get("index"), "visible potion slot"), x.get("kind"))
              for x in _list(obs.get("potions"), "visible potions")]
             == [(x["slot_index"], x["id"]) for x in p.get("potions", [])],
             "ready visible potions mismatch")
    rewards = [_dict(x, "reward") for x in _list(obs.get("rewards"), "rewards")]
    reward_refs = tuple(_str(x.get("ref"), "reward ref") for x in rewards)
    _require(len(set(reward_refs)) == len(reward_refs)
             and not set(reward_refs) & set(refs)
             and not set(reward_refs) & old_refs
             and _list(ready["reward_refs"], "owned reward refs") == list(reward_refs)
             and all(x.get("enabled") is True and _int(x.get("index"), "reward index") == i
                     for i, x in enumerate(rewards)), "ready set/reward scope mismatch")
    _require(not set(card_refs) & (set(reward_refs) | set(refs)), "aliased restored card domain")
    card_ref = _offer(s, validation.plan.new_offer, legacy=False)
    _require(card_ref != validation.original_card_reward_ref, "reused old card reward")
    return ReadyRewardCheckpointValidation(validation, cap.epoch + 1, obs["revision"], refs[0],
                                           refs[1], cap.player_kind, refs[2], refs[3], refs[4],
                                           refs[5], reward_refs, card_ref, _json(receipt), _json(s))
