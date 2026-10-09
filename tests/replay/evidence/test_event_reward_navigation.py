"""Event reward lineage survives only authenticated reward operations."""

import copy
import json
from pathlib import Path

import pytest

import autospire.replay.evidence.source_rewards as source_rewards
import autospire.replay.execution.segment as execution_segment

ROOT = Path(__file__).parents[3]


def reward_run(monkeypatch, *, mode="screen", fault=None, version=6, stale_event_acquire=False,
               special=False, special_callback=True, exit_before_proceed=False, exit_cleanup=False,
               recording_exit=False):
    initial = json.loads((ROOT / "tests/fixtures/protocol/noncombat.json").read_text())["steps"][0]["before"]
    template = json.loads((ROOT / "tests/fixtures/protocol/card-rewards.json").read_text())["steps"][2]["before"]
    event_id = "NEOW" if mode == "skip" else "BRAIN_LEECH"
    option = event_id + ".pages.INITIAL.options.REWARD"
    initial["autospire"]["choices"][0].update(kind=option, context="EVENT." + event_id + ":INITIAL", enabled=True)
    deck = [c for c in initial["autospire"]["cards"] if c["zone"] == "deck"]
    offered = [c for c in template["autospire"]["cards"] if c["zone"] == "offer"]
    signature = [{"kind": c["kind"], "upgrade": c["upgrade"]} for c in offered]

    def legal(tokens, args=None):
        return {"tokens": tokens, "command": {"cmd": "action", "action": tokens[0], "args": args or {}}}

    screen = copy.deepcopy(initial)
    screen["decision"] = "reward_screen"
    screen["autospire"].update(choices=[], prompt=None, rewards=[{
        "ref": "reward1", "index": 0, "kind": "card", "model_id": "none", "amount": None,
        "reward_type": "card", "enabled": True,
    }], legal_actions=[legal(["take_reward", "reward1"], {"reward_index": 0}), legal(["leave_rewards"])])
    screen["replay_evidence"] = {"reward_offers": [{"ref": "reward1", "cards": signature}]}
    selecting = copy.deepcopy(screen)
    selecting["decision"] = "card_reward"
    selecting["autospire"].update(prompt=template["autospire"]["prompt"], cards=deck + offered, rewards=[])
    selecting["autospire"]["legal_actions"] = [
        legal(["select_card_reward", c["ref"]], {"card_index": i}) for i, c in enumerate(offered)
    ]
    after = copy.deepcopy(screen)
    after["autospire"]["rewards"] = []
    after["autospire"]["legal_actions"] = [legal(["leave_rewards"])]
    selected = copy.deepcopy(offered[0])
    selected.update(zone="deck", index=len(deck))
    after["autospire"]["cards"] = deck + [selected]
    after["replay_evidence"]["reward_offers"] = []
    mapped = copy.deepcopy(after)
    mapped["decision"] = "map_select"
    mapped["autospire"]["legal_actions"] = []
    if mode == "direct":
        after = mapped
    if mode == "skip":
        second_signature = [{"kind": "CARD.BASH", "upgrade": 0}]
        screen["autospire"]["rewards"].append({
            "ref": "reward2", "index": 1, "kind": "card", "model_id": "none", "amount": None,
            "reward_type": "card", "enabled": True,
        })
        screen["replay_evidence"]["reward_offers"].append({"ref": "reward2", "cards": second_signature})
        after["autospire"]["rewards"] = [{**screen["autospire"]["rewards"][1], "index": 0}]
        after["replay_evidence"]["reward_offers"] = [{"ref": "reward2", "cards": second_signature}]

    loc = {"act": 1, "floor": 3}
    offer = {"t": "decision", **loc, "decision_type": "card_reward", "source": "reward", "decision_id": 2,
             "decline_available": True, "options": [
                 {"option_index": i, "option_kind": "card", "option_id": c["kind"].split(".", 1)[1],
                  "instance_id": 100 + i, "up": c["upgrade"], "selectable": True, "presented": True}
                 for i, c in enumerate(offered)]}
    events = [{"t": "header", "replay_version": version, "character": "IRONCLAD", "ascension": 0, "seed": "fixture"},
              {"t": "room", **loc, "kind": "event", "id": event_id},
              {"t": "gold", **loc, "gold": initial["player"]["gold"]},
              {"t": "decision", **loc, "decision_type": "event", "event_id": event_id, "decision_id": 1,
               "options": [{"option_id": option, "selectable": True}]},
              {"t": "outcome", **loc, "decision_type": "event", "decision_id": 1,
               "outcome": "chosen", "option_id": option}, offer,
              {"t": "acquire", **loc, "source": "reward", "decision_id": 2, "c": 100,
               "id": offered[0]["kind"].split(".", 1)[1], "option_index": 0},
              {"t": "resolve", **loc, "reward_kind": "CardReward"},
              {"t": "deck", **loc, "cards": [
                  {"c": i + 1, "id": c["kind"].split(".", 1)[1], "up": c["upgrade"]}
                  for i, c in enumerate(after["autospire"]["cards"])]}]
    if special:
        reward = screen["autospire"]["rewards"][0]
        reward.update(kind="special_card", model_id=offered[0]["kind"], card=offered[0]["ref"])
        screen["autospire"]["cards"] = deck + [offered[0]]
        screen["replay_evidence"]["reward_offers"] = []
        after["autospire"]["relics"] = [{"kind": "RELIC.BOOK_OF_FIVE_RINGS", "counter": 2}]
        events[6].update(source="granted", up=offered[0]["upgrade"])
        events[7]["reward_kind"] = "SpecialCardReward"
        events.pop(5)
        if special_callback:
            events.insert(6, {"t": "relic_counter", **loc, "id": "BOOK_OF_FIVE_RINGS", "n": 2})
        if fault == "special_counter":
            after["autospire"]["relics"][0]["counter"] = 1
        elif fault == "special_missing_deck":
            after["autospire"]["cards"] = deck
        elif fault == "special_pending_reward":
            after["autospire"]["rewards"] = [reward]
        elif fault == "special_boundary":
            events.insert(6, {"t": "room_exit", **loc})
        elif fault == "special_wrong_floor":
            events[6]["floor"] += 1
        elif fault in {"special_trace_floor", "special_trace_zero"}:
            for event in events[5:]:
                if event.get("t") in {"acquire", "relic_counter", "resolve"}:
                    event["floor"] = 999 if fault == "special_trace_floor" else 0
        elif fault == "special_after_exit":
            events.insert(5, {"t": "room_exit", **loc})
        elif fault == "special_input":
            events.insert(6, {"t": "play", **loc, "c": 50})
        elif fault == "special_missing_completion":
            events = [e for e in events if e.get("reward_kind") != "SpecialCardReward"]
        elif fault == "special_duplicate_completion":
            at = next(i for i, e in enumerate(events) if e.get("reward_kind") == "SpecialCardReward")
            events.insert(at + 1, copy.deepcopy(events[at]))
    if stale_event_acquire:
        # The recorder left another reward's decision id active and labelled
        # this acquisition as event; the offered instance is still exact.
        acquire = next(e for e in events if e['t'] == 'acquire')
        acquire.update(source='event', decision_id=99)
        other = copy.deepcopy(offer)
        other['decision_id'] = 99
        for option in other['options']:
            option['instance_id'] += 1000
        events.insert(events.index(acquire), other)
        events.insert(events.index(acquire) + 1, {'t': 'relic_counter', **loc, 'id': 'BOOK_OF_FIVE_RINGS', 'n': 1})
    if mode == "skip":
        events.extend([{**offer, "decision_id": 3, "options": [{"option_index": 0, "option_kind": "card",
                         "option_id": "BASH", "instance_id": 200, "up": 0, "selectable": True, "presented": True}]},
                       {"t": "outcome", **loc, "decision_type": "card_reward", "decision_id": 3, "outcome": "skip"}])
    events.extend([{"t": "decision", **loc, "decision_type": "event", "event_id": event_id,
                    "decision_id": 4, "options": [], "n_presented": 0, "n_selectable": 0},
                   {"t": "outcome", **loc, "decision_type": "event", "decision_id": 4,
                    "outcome": "chosen", "option_id": "PROCEED"}])
    if mode == "gold":
        screen["autospire"]["rewards"][0].update(kind="gold", amount=15, reward_type="gold")
        screen["replay_evidence"]["reward_offers"] = []
        after = copy.deepcopy(mapped)
        after["player"]["gold"] += 15
        after["autospire"]["cards"] = deck
        events = events[:5] + [
            {"t": "gold", **loc, "gold": after["player"]["gold"]},
            {"t": "resolve", **loc, "reward_kind": "GoldReward", "gold": 15},
        ] + events[-2:]
    if fault == "wrong_context":
        initial["autospire"]["choices"][0]["context"] = "EVENT.OTHER:INITIAL"
    elif fault == "wrong_offer":
        offer["options"][0]["option_id"] = "FAKE"
    elif fault == "disabled_offer":
        offer["options"][0]["selectable"] = False
    elif fault == "wrong_offer_kind":
        offer["options"][0]["option_kind"] = "potion"
    elif fault == "wrong_offer_count":
        offer["n_presented"] = 99
    elif fault == "wrong_acquire":
        events[6]["id"] = "FAKE"
    elif fault == "wrong_hp":
        events.insert(-2, {"t": "hp", **loc, "dst": "player", "hp": after["player"]["hp"] - 1})
    elif fault == "fake_relic":
        events.insert(-2, {"t": "relic", **loc, "id": "FAKE_RELIC"})
    elif fault == "missing_offer":
        events.remove(offer)
    elif fault == "missing_completion":
        events.pop(7)
    elif fault == "extra_completion":
        events.insert(8, {"t": "resolve", **loc, "reward_kind": "CardReward"})
    elif fault == "wrong_completion_location":
        events[7]["floor"] += 1
    elif fault == "source_deck":
        events[8]["cards"] = []
    elif fault == "missing_native_offer":
        screen["replay_evidence"]["reward_offers"] = []
    elif fault == "extra_native_reward":
        after["autospire"]["rewards"].append({"ref": "unexpected", "index": 3, "kind": "gold", "amount": 5,
                                                "model_id": "none", "reward_type": "gold", "enabled": True})
    elif fault == "initial_reward_silently_disappears":
        screen["autospire"]["rewards"].append({"ref": "missing", "index": 1, "kind": "card", "amount": None,
                                                 "model_id": "none", "reward_type": "card", "enabled": True})
        screen["replay_evidence"]["reward_offers"].append({"ref": "missing", "cards": [{"kind": "CARD.BASH", "upgrade": 0}]})
    elif fault == "selected_reward_still_pending":
        after["autospire"]["rewards"] = copy.deepcopy(screen["autospire"]["rewards"])
    elif fault == "unmatched_history":
        after["replay_evidence"]["generated_cards"] = [{"ref": "unlogged", "kind": "CARD.BASH"}]
    elif fault == "missing_skip":
        events = [e for e in events if not (e["t"] == "outcome" and e.get("outcome") == "skip")]
    elif fault == "wrong_skip_offer":
        events[-4]["options"][0]["option_id"] = "FAKE"
    elif fault == "wrong_skip_kind":
        events[-4]["options"][0]["option_kind"] = "potion"
    elif fault == "duplicate_skip":
        events.insert(-2, copy.deepcopy(events[-3]))
    elif fault == "input_after_skip":
        reward = {"ref": "gold_after_skip", "index": 1, "kind": "gold", "amount": 15,
                  "model_id": "none", "reward_type": "gold", "enabled": True}
        screen["autospire"]["rewards"].append(reward)
        after["autospire"]["rewards"].append(reward)
        after["autospire"]["legal_actions"].append(legal(["take_reward", reward["ref"]], {"reward_index": 1}))
        events.insert(-2, {"t": "resolve", **loc, "reward_kind": "GoldReward", "gold": 15})
    elif fault == "nonempty_proceed_offer":
        events[-2]["options"] = [{"option_id": "PROCEED", "selectable": True}]
    elif fault == "wrong_proceed_event":
        events[-2]["event_id"] = "OTHER"
    elif fault is not None and fault.startswith("duplicate_proceed"):
        events.append(copy.deepcopy(events[-1]))
        if fault == "duplicate_proceed_decision":
            events[-1]["decision_id"] += 1
        elif fault == "duplicate_proceed_floor":
            events[-1]["floor"] += 1
        elif fault == "duplicate_proceed_option":
            events[-1]["option_id"] = "OTHER"
        elif fault == "duplicate_proceed_interleaved":
            events.insert(-1, {"t": "deck", **loc, "cards": []})
        elif fault == "duplicate_proceed_alias":
            events.insert(-1, {"t": "room_exit", **loc})
    elif fault in {"room", "room_exit", "act"}:
        events.insert(-2, {"t": fault, **loc, "kind": "event", "id": event_id})
    elif fault == "native_leave_unfinished":
        mapped["decision"] = "event_choice"
    elif fault == "repeated_reward_instance":
        events.insert(-2, copy.deepcopy(next(e for e in events if e['t'] == 'acquire')))
    elif fault == "overwritten_reward_offer":
        events.insert(events.index(offer) + 1, copy.deepcopy(offer))
    elif fault in {'reward_room_exit', 'reward_aliased_room'}:
        acquire_index = next(i for i, e in enumerate(events) if e['t'] == 'acquire')
        events.insert(acquire_index, {'t': 'room_exit' if fault == 'reward_room_exit' else 'room',
                                     **loc, 'kind': 'event', 'id': event_id})
    if exit_before_proceed or recording_exit:
        # The source really chose skip, but this adapter defers its native
        # operation until PROCEED. Matching the final inventory cannot prove it.
        if exit_before_proceed:
            events = events[:-2]
        if exit_cleanup:
            events.append(dict(t='hp', **loc, dst='player', hp=0, d=-after['player']['hp']))
        events.append(dict(t='end', **loc, terminal_reason='left_run', capture_status='complete',
                           is_game_over=False, hp=after['player']['hp'], max_hp=after['player']['max_hp'],
                           final_deck=[dict(id=c['kind'].split('.', 1)[1], up=c['upgrade'])
                                       for c in after['autospire']['cards'] if c['zone'] == 'deck'],
                           final_relics=[r['kind'].split('.', 1)[1] for r in after['autospire']['relics']]))
        for frame in (initial, screen, selecting, after, mapped):
            for key in ('generated_cards', 'drawn_cards', 'played_cards', 'selections', 'spawned_enemies'):
                frame.setdefault('replay_evidence', {}).setdefault(key, [])
    for seq, event in enumerate(events):
        event["s"] = seq
    if fault == "duplicate_proceed_alias":
        events[-2]["s"] = events[-3]["s"]
    if fault == 'reward_aliased_room':
        next(e for e in events[2:] if e['t'] == 'room')['s'] = events[1]['s']
    original = copy.deepcopy(events)
    submitted = []

    class Client:
        def __init__(self, engine):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def request(self, command):
            return initial
        def submit(self, prefix, *, revision):
            submitted.append(prefix)
            if prefix[0] == "choose_option":
                return selecting if mode == "direct" else screen
            if prefix[0] == "take_reward":
                return after if mode == "gold" or special else selecting
            if prefix[0] == "select_card_reward":
                return after
            if prefix == ("leave_rewards",):
                return mapped
            raise AssertionError(prefix)
    monkeypatch.setattr(execution_segment, "EngineClient", Client)
    result, samples = execution_segment._convert_segment(events, ROOT, include_noncombat=True)
    assert events == original
    return result, samples, submitted


@pytest.mark.parametrize("callback", [False, True])
def test_special_reward_starts_at_acquisition_before_counter(monkeypatch, callback):
    result, _, submitted = reward_run(monkeypatch, special=True, special_callback=callback)
    assert result["checks"].get("special_card_reward") == 1, result
    assert submitted.count(("take_reward", "reward1")) == 1
    assert next(a for a in result["actions"] if a["action"] == "take_reward")["sequence"] == 5


@pytest.mark.parametrize("fault", ["special_counter", "special_missing_deck", "special_pending_reward",
                                   "special_boundary", "special_wrong_floor", "special_input",
                                   "special_trace_floor", "special_trace_zero", "special_after_exit",
                                   "special_missing_completion", "special_duplicate_completion"])
def test_special_reward_rejects_unverified_callback_or_completion(monkeypatch, fault):
    result, _, _ = reward_run(monkeypatch, special=True, fault=fault)
    if fault in {"special_trace_floor", "special_trace_zero"}:
        assert result["error"] == "input order: unfinished input crossed source scope", result
    else:
        assert "special card reward" in result.get("error", ""), result


@pytest.mark.parametrize("mode", ["direct", "screen", "skip"])
def test_event_rewards_complete_before_legacy_navigation(monkeypatch, mode):
    result, samples, submitted = reward_run(monkeypatch, mode=mode)
    assert result["error"] == "missing terminal", result
    assert result["checks"]["v6_event_reward_navigation_normalized"] == 1
    proof = result["normalized_navigation"][0]
    assert proof["reward_source_sequences"] and proof["reward_completion_sequences"]
    assert bool(proof["skipped_reward_sequences"]) is (mode == "skip")
    assert [a[0] for a in submitted].count("leave_rewards") == (mode != "direct")
    assert not samples


@pytest.mark.parametrize('exit_cleanup', [False, True])
@pytest.mark.parametrize('mode', ['screen', 'skip'])
def test_recording_exit_requires_recorded_reward_skip_to_be_executed(monkeypatch, mode, exit_cleanup):
    result, samples, submitted = reward_run(monkeypatch, mode=mode,
                                            exit_before_proceed=True, exit_cleanup=exit_cleanup)
    assert [action[0] for action in submitted] == ['choose_option', 'take_reward', 'select_card_reward']
    if mode == 'skip':
        boundary = 'recording-exit cleanup' if exit_cleanup else 'recording end'
        assert result['error'] == boundary + ' has pending source obligation', result
        assert not result.get('recording_end')
        assert not samples
    else:
        assert result.get('recording_end'), result
        assert not result['success'] and len(samples) == 3


def test_recorded_skip_owns_the_single_native_leave_and_player_label(monkeypatch):
    result, samples, submitted = reward_run(monkeypatch, mode="skip", recording_exit=True)
    assert result.get("recording_end"), result
    assert submitted.count(("leave_rewards",)) == 1
    skip = next(item for item in result["input_order"] if item["operation"] == "leave_rewards")
    proceed = next(item for item in result["input_order"] if item["operation"] == "event_navigation")
    assert skip["source_consumed"] and skip["effects_complete"] and not skip["derived"]
    assert proceed["derived"] and proceed["effects_complete"]
    assert skip["ordinal"] == proceed["ordinal"]
    leave = next(item for item in result["actions"] if item["action"] == "leave_rewards")
    assert leave["sequence"] == skip["source_sequence"]
    assert leave["submission_index"] > leave["source_index"]
    assert not leave.get("mechanical")
    labels = [item for item in samples if item["action"] == ["leave_rewards"]]
    assert len(labels) == 1 and labels[0]["sequence"] == skip["source_sequence"]


def test_event_gold_reward_requires_actual_matching_native_completion(monkeypatch):
    result, samples, submitted = reward_run(monkeypatch, mode="gold")
    assert result["error"] == "missing terminal", result
    assert result["checks"]["v6_event_reward_navigation_normalized"] == 1
    assert result["normalized_navigation"][0]["reward_source_sequences"] == [6]
    assert result["normalized_navigation"][0]["reward_completion_sequences"] == [6]
    assert [a[0] for a in submitted] == ["choose_option", "take_reward"]
    assert not samples


@pytest.mark.parametrize("fault", [
    "wrong_context", "wrong_offer", "disabled_offer", "wrong_offer_kind", "wrong_offer_count",
    "wrong_acquire", "missing_offer", "missing_completion", "extra_completion",
    "wrong_completion_location", "source_deck", "missing_native_offer", "extra_native_reward", "unmatched_history",
    "selected_reward_still_pending",
    "initial_reward_silently_disappears",
    "wrong_hp", "fake_relic",
    "nonempty_proceed_offer", "wrong_proceed_event", "room", "room_exit", "act", "native_leave_unfinished",
])
def test_event_reward_navigation_rejects_unproved_history(monkeypatch, fault):
    result, samples, _ = reward_run(monkeypatch, fault=fault)
    assert result["error"] != "missing terminal", result
    assert not samples
    assert not result["normalized_navigation"]


@pytest.mark.parametrize("mode", ["direct", "screen", "skip", "gold"])
def test_repeated_finished_event_proceed_is_only_map_navigation(monkeypatch, mode):
    baseline, _, original_inputs = reward_run(monkeypatch, mode=mode)
    result, samples, submitted = reward_run(monkeypatch, mode=mode, fault="duplicate_proceed")
    assert result["error"] == "missing terminal", result
    assert result["checks"]["v6_repeated_event_navigation"] == 1
    assert result["actions"] == baseline["actions"]
    assert submitted == original_inputs
    assert result["normalized_navigation"][-1]["origin"] == "v6_repeated_completed_event_navigation"
    assert not samples


@pytest.mark.parametrize("fault", ["duplicate_proceed_decision", "duplicate_proceed_floor",
                                  "duplicate_proceed_option", "duplicate_proceed_interleaved",
                                  "duplicate_proceed_alias"])
def test_repeated_proceed_requires_identical_adjacent_navigation(monkeypatch, fault):
    result, samples, _ = reward_run(monkeypatch, fault=fault)
    assert result["error"] != "missing terminal", result
    assert not result["checks"].get("v6_repeated_event_navigation")
    assert not samples


@pytest.mark.parametrize("fault", ["missing_skip", "wrong_skip_offer", "wrong_skip_kind", "duplicate_skip", "input_after_skip"])
def test_explicit_event_reward_skip_must_match_pending_native_reward(monkeypatch, fault):
    result, samples, submitted = reward_run(monkeypatch, mode="skip", fault=fault)
    assert result["error"] != "missing terminal", result
    assert not result["normalized_navigation"]
    assert ("leave_rewards",) not in submitted
    assert not samples
    if fault == "input_after_skip":
        assert result["error"] == "unsupported event input after deferred reward skip"


@pytest.mark.parametrize("mode", ["direct", "screen", "skip"])
def test_v7_reward_navigation_is_unchanged(monkeypatch, mode):
    result, _, _ = reward_run(monkeypatch, mode=mode, version=7)
    assert result["error"] == "event option mismatch", result
    assert not result["normalized_navigation"]


def test_v7_event_label_and_stale_decision_id_use_same_room_reward_instance(monkeypatch):
    result, _, submitted = reward_run(monkeypatch, version=7, stale_event_acquire=True)
    assert result['checks']['instance_bound_event_card_reward'] == 1, result
    assert [p[0] for p in submitted[:3]] == ['choose_option', 'take_reward', 'select_card_reward']
    assert result['error'] == 'event option mismatch', result


@pytest.mark.parametrize('fault', ['wrong_offer', 'disabled_offer', 'wrong_offer_count'])
def test_instance_bound_event_reward_still_validates_offer(monkeypatch, fault):
    result, _, submitted = reward_run(monkeypatch, version=7, stale_event_acquire=True, fault=fault)
    assert 'select_card_reward' not in [p[0] for p in submitted], result
    assert not result['checks'].get('instance_bound_event_card_reward')


@pytest.mark.parametrize('fault,error', [
    ('repeated_reward_instance', 'event reward instance already acquired'),
    ('overwritten_reward_offer', 'ambiguous event reward instance'),
])
def test_event_reward_instance_cannot_reuse_acquisition_or_hidden_offer(monkeypatch, fault, error):
    result, _, submitted = reward_run(monkeypatch, version=7, stale_event_acquire=True, fault=fault)
    assert result['error'] == error, result
    assert [p[0] for p in submitted].count('select_card_reward') == (fault == 'repeated_reward_instance')


@pytest.mark.parametrize('fault', ['reward_room_exit', 'reward_aliased_room'])
def test_event_reward_instance_cannot_cross_actual_room_boundary(monkeypatch, fault):
    result, _, submitted = reward_run(monkeypatch, version=7, stale_event_acquire=True, fault=fault)
    assert 'select_card_reward' not in [p[0] for p in submitted], result
    assert not result['checks'].get('instance_bound_event_card_reward')


@pytest.mark.parametrize('fault', ['foreign_floor', 'foreign_act', 'old_room', 'future_offer',
                                 'foreign_instance', 'boolean_instance', 'wrong_kind', 'wrong_source',
                                 'boolean_act', 'float_floor'])
def test_event_reward_instance_binding_rejects_out_of_scope_offer(fault):
    room = dict(s=10, act=1, floor=3)
    event = dict(s=20, act=1, floor=3, source='event', c=100)
    offer = dict(s=15, act=1, floor=3, source='reward', decision_type='card_reward',
                 options=[dict(instance_id=100, option_kind='card')])
    if fault == 'foreign_floor':
        offer['floor'] = 4
    elif fault == 'foreign_act':
        offer['act'] = 2
    elif fault == 'old_room':
        offer['s'] = 9
    elif fault == 'future_offer':
        offer['s'] = 21
    elif fault == 'foreign_instance':
        offer['options'][0]['instance_id'] = 101
    elif fault == 'boolean_instance':
        event['c'] = True
        offer['options'][0]['instance_id'] = 1
    elif fault == 'wrong_kind':
        offer['options'][0]['option_kind'] = 'potion'
    elif fault == 'wrong_source':
        offer['source'] = 'event'
    elif fault == 'boolean_act':
        offer['act'] = True
    elif fault == 'float_floor':
        room['floor'] = 3.0
    assert source_rewards.event_reward_instance_offer(event, {1: offer}, room) is None


def test_event_reward_instance_requires_unique_offer():
    room = dict(s=10, act=1, floor=3)
    event = dict(s=20, act=1, floor=3, source='event', c=100)
    offer = dict(s=15, act=1, floor=3, source='reward', decision_type='card_reward',
                 options=[dict(instance_id=100, option_kind='card')])
    with pytest.raises(ValueError, match='ambiguous event reward instance'):
        source_rewards.event_reward_instance_offer(event, {1: offer, 2: copy.deepcopy(offer)}, room)
