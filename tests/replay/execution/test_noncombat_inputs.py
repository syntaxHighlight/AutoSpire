"""Noncombat source ownership stays separate from submission and native proof."""

import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

import autospire.replay.execution.converter as converter
import autospire.replay.execution.segment as segment
from autospire.replay.execution.combat_inputs import CombatInputs
from autospire.replay.execution.input_order import InputOrder
from autospire.replay.execution.noncombat_inputs import (
    InputCommand,
    NoncombatInput,
    NoncombatInputs,
)


def run_for(rows):
    order = InputOrder(rows)
    organizer = NoncombatInputs(rows, order)
    run = SimpleNamespace(
        logs=rows,
        input_order=order,
        noncombat_inputs=organizer,
        event_choice=None,
        recorder_version=6,
        state={"decision": "reward_screen"},
        index=0,
        e=rows[0],
        seq=rows[0]["s"],
        t=rows[0]["t"],
        passive_turn=SimpleNamespace(pending=None),
        effect_potion=SimpleNamespace(pending=None),
        preplay=SimpleNamespace(pending=None),
        passive_hp=SimpleNamespace(require_idle=lambda run: None, require_drained=lambda run: None),
        turn_end_cards=SimpleNamespace(require_idle=lambda run: None, available=False),
        blocked_auto=SimpleNamespace(require_idle=lambda run: None),
        played_cursor=0,
        drawn_cursor=0,
        generated_cursor=0,
        selection_cursor=0,
        spawned_cursor=0,
        departure_cursor=0,
        creature_enabled=False,
        resources=SimpleNamespace(gold_ledger=None),
    )

    def check(ok, message):
        if not ok:
            raise ValueError(message)

    run.check = check
    submitted = []

    def act(actual, command, *, source_input):
        ordinal = order.mark_submitted(source_input, at_index=actual.index)
        submitted.append((command, source_input, ordinal))

    run.inputs = SimpleNamespace(act=act)
    return run, submitted


def at(run, index):
    run.index = index
    run.e = run.logs[index]
    run.seq, run.t = run.e["s"], run.e["t"]


def command(prefix, **kwargs):
    yield InputCommand(prefix, **kwargs)


@pytest.mark.parametrize("phase,fault", [
    ("combat_play", None), ("card_select", None), ("event_choice", None),
    ("combat_play", "location"), ("combat_play", "room"), ("combat_play", "missing"),
])
def test_event_combat_entry_leaves_opening_effects_to_combat_validation(phase, fault):
    rows = [
        dict(t="outcome", s=10, act=1, floor=3, decision_type="event",
             outcome="chosen", option_id="FIGHT"),
        dict(t="room", s=11, act=1, floor=3, kind="combat"),
    ]
    if fault == "location":
        rows[1]["floor"] += 1
    elif fault == "room":
        rows[1]["kind"] = "event"
    elif fault == "missing":
        rows[1]["t"] = "gap"
    run, submitted = run_for(rows)
    run.state = {"decision": "event_choice"}
    submit = run.inputs.act

    def enter(actual, prefix, *, source_input):
        submit(actual, prefix, source_input=source_input)
        actual.state = dict(decision=phase, replay_evidence={"drawn_cards": [{"ref": "opening"}]})
        if phase != "event_choice":
            actual.state["round"] = 1

    run.inputs.act = enter
    run.noncombat_inputs.execute(
        run, NoncombatInput("outcome", 0, 0, 0), command(("choose_option", "fight"))
    )
    run.noncombat_inputs.after_source(run)
    assert len(submitted) == 1
    if phase != "combat_play" or fault:
        with pytest.raises(ValueError, match="unfinished input crossed source scope"):
            run.input_order.guard_source(1)
    else:
        run.input_order.guard_source(1)
        run.input_order.require_idle()
        # Entry completion must not consume or discard the unvalidated draw.
        assert run.drawn_cursor == 0
        assert len(run.state["replay_evidence"]["drawn_cards"]) == 1


def test_multiple_recorded_skips_consume_their_markers_before_one_native_submission():
    rows = [
        dict(t="outcome", s=10, decision_type="card_reward", decision_id=1, outcome="skip"),
        dict(t="outcome", s=10, decision_type="card_reward", decision_id=2, outcome="skip"),
        dict(t="outcome", s=11, decision_type="event", outcome="chosen", option_id="PROCEED"),
    ]
    run, submitted = run_for(rows)
    for index in (0, 1):
        at(run, index)
        run.noncombat_inputs.submit_due(run)
        run.noncombat_inputs.after_source(run)
    assert submitted == []
    assert all(
        item["source_consumed"] and not item["submitted"] for item in run.input_order.audit()
    )

    at(run, 2)
    run.noncombat_inputs.execute(
        run, NoncombatInput("outcome", 2, 2, 2), command(("leave_rewards",), mechanical=True)
    )
    assert len(submitted) == 1
    _, source, ordinal = submitted[0]
    assert source.source_index == 0 and source.source_sequence == 10
    assert not source.mechanical
    run.noncombat_inputs.after_source(run)
    run.input_order.require_idle()
    audit = run.input_order.audit()
    assert [item["source_index"] for item in audit] == [0, 1, 2]
    assert [item["ordinal"] for item in audit] == [ordinal] * 3
    assert [item["derived"] for item in audit] == [False, True, True]


def skipped_reward_rows(*, late=False):
    rows = [
        dict(t="room", s=150, act=1, floor=2, kind="combat"),
        dict(t="decision", s=151, act=1, floor=2, decision_type="card_reward",
             decision_id=3, source="reward", decline_available=True),
    ]
    if late:
        rows.append(dict(t="outcome", s=157, act=1, floor=2, decision_type="map_node",
                         decision_id=4, outcome="chosen", option_id="0,2"))
    rows.extend([
        dict(t="room_exit", s=158, act=1, floor=2, kind="combat"),
        dict(t="outcome", s=159, act=1, floor=2, decision_type="card_reward",
             decision_id=3, outcome="skip"),
        dict(t="room", s=160, act=1, floor=3, kind="combat", coord="0,2"),
    ])
    return rows


def skip_run(rows):
    run, submitted = run_for(rows)
    fixture = Path(__file__).parents[2] / "fixtures/protocol/card-rewards.json"
    run.state = json.loads(fixture.read_text())["steps"][0]["before"]
    rewards = run.state["autospire"]["rewards"]
    removed = rewards.pop()
    run.state["autospire"]["legal_actions"] = [
        action for action in run.state["autospire"]["legal_actions"]
        if removed["ref"] not in action["tokens"]
    ]
    act = run.inputs.act

    def submit(actual, prefix, *, source_input):
        act(actual, prefix, source_input=source_input)
        if prefix[0] == "leave_rewards":
            actual.state = deepcopy(actual.state)
            actual.state["decision"] = "map_select"
            actual.state["autospire"]["rewards"] = []
        elif prefix[0] == "travel":
            actual.state = {"decision": "card_select", "round": 1,
                            "replay_evidence": {"drawn_cards": [{}]}}

    run.inputs.act = submit

    def map_outcome():
        yield from run.noncombat_inputs.leave_to_map(run)
        yield InputCommand(("travel", "node"))

    run.input_outcome = map_outcome
    return run, submitted


def test_room_exit_skip_submits_at_its_own_position_and_completes():
    rows = skipped_reward_rows()
    run, submitted = skip_run(rows)
    at(run, 3)
    run.noncombat_inputs.submit_due(run)
    run.noncombat_inputs.after_source(run)
    assert [prefix for prefix, _, _ in submitted] == [("leave_rewards",)]
    source = submitted[0][1]
    assert source.source_index == source.submit_before_index == source.completion_index == 3
    assert source.parameters["skip_decision_ids"] == [3]
    run.input_order.require_idle()


def test_late_skip_is_navigation_child_and_completes_despite_new_combat_prompt():
    rows = skipped_reward_rows(late=True)
    run, submitted = skip_run(rows)
    at(run, 2)
    run.noncombat_inputs.submit_due(run)
    run.noncombat_inputs.after_source(run)
    parent = run.input_order.lookup(2, "leave_rewards")
    child = run.input_order.lookup(4, "skip_card_reward")
    assert child.parent == parent.key
    assert not run.input_order.audit()[0]["effects_complete"]
    for index in (3, 4):
        at(run, index)
        run.noncombat_inputs.submit_due(run)
        run.noncombat_inputs.after_source(run)
    assert [prefix[0] for prefix, _, _ in submitted] == ["leave_rewards", "travel"]
    run.input_order.require_idle()
    audit = run.input_order.audit()
    derived = next(item for item in audit if item["source_index"] == 4)
    assert derived["derived"] and derived["ordinal"] == audit[0]["ordinal"]
    assert derived["consumed_at"] == 4


@pytest.mark.parametrize("fault", ["missing_offer", "not_declineable", "already_taken", "no_cards", "cross_room"])
def test_skip_callback_requires_unclaimed_cards_and_matching_source_offer(fault):
    rows = skipped_reward_rows(late=True)
    if fault == "missing_offer":
        rows[1]["decision_id"] = 8
    elif fault == "not_declineable":
        rows[1]["decline_available"] = False
    elif fault == "already_taken":
        rows.insert(2, dict(t="acquire", s=152, act=1, floor=2, source="reward",
                            decision_id=3, id="BASH", c=1))
    elif fault == "cross_room":
        rows.insert(4, dict(t="room", s=158, act=1, floor=3))
    run, submitted = skip_run(rows)
    if fault == "no_cards":
        run.state["autospire"]["rewards"] = run.state["autospire"]["rewards"][:1]
        card_ref = next(action["tokens"][1] for action in run.state["autospire"]["legal_actions"]
                        if action["tokens"][0] == "skip_reward"
                        and action["tokens"][1] != run.state["autospire"]["rewards"][0]["ref"])
        run.state["autospire"]["legal_actions"] = [
            action for action in run.state["autospire"]["legal_actions"]
            if card_ref not in action["tokens"]
        ]
    at(run, next(i for i, row in enumerate(rows) if row.get("decision_type") == "map_node"))
    if fault == "cross_room":
        run.noncombat_inputs.submit_due(run)
        at(run, next(i for i, row in enumerate(rows) if row.get("outcome") == "skip"))
    with pytest.raises(ValueError, match="reward.*skip"):
        run.noncombat_inputs.submit_due(run)
    if fault != "cross_room":
        assert submitted == []


def typed_skip_offer(run, *, native_kind="CARD.BASH"):
    offer = next(row for row in run.logs if row.get("decision_type") == "card_reward"
                 and row.get("t") == "decision")
    offer["options"] = [dict(option_kind="card", option_index=0, option_id="BASH",
                             up=0, presented=True, selectable=True)]
    reward = next(reward for reward in run.state["autospire"]["rewards"]
                  if reward["kind"] == "card")
    run.state["replay_evidence"] = {"reward_offers": [
        dict(ref=reward["ref"], cards=[dict(kind=native_kind, upgrade=0)])
    ]}


def test_equal_callback_count_cannot_match_different_native_card_offer():
    run, submitted = skip_run(skipped_reward_rows(late=True))
    typed_skip_offer(run, native_kind="CARD.DEFEND_IRONCLAD")
    at(run, 2)
    with pytest.raises(ValueError, match="offer signature mismatch"):
        run.noncombat_inputs.submit_due(run)
    assert submitted == []


def test_skip_reward_noop_is_not_completed():
    rows = skipped_reward_rows()
    rows.pop(2)
    run, submitted = skip_run(rows)
    at(run, 2)
    with pytest.raises(ValueError, match="skip removal mismatch"):
        run.noncombat_inputs.submit_due(run)
    assert [prefix[0] for prefix, _, _ in submitted] == ["skip_reward"]
    assert not run.input_order.audit()[0]["effects_complete"]


def test_missing_skip_offer_metadata_does_not_search_unrelated_rewards():
    rows = skipped_reward_rows()
    rows.pop(2)
    run, submitted = skip_run(rows)
    rewards = run.state['autospire']['rewards']
    card = next(reward for reward in rewards if reward['kind'] == 'card')
    rewards.append(dict(card, ref='unrelated-offer', index=2))
    command = deepcopy(next(action for action in run.state['autospire']['legal_actions']
                            if action['tokens'] == ['skip_reward', card['ref']]))
    command['tokens'][1] = 'unrelated-offer'
    command['command']['args']['reward_index'] = 2
    run.state['autospire']['legal_actions'].append(command)
    at(run, 2)
    with pytest.raises(ValueError, match='skip lacks source offer identity'):
        run.noncombat_inputs.submit_due(run)
    assert submitted == []


@pytest.mark.parametrize("fault", [None, "another_card", "other_reward", "noop"])
def test_all_card_decline_requires_complete_offer_set_and_native_removal(fault):
    rows = skipped_reward_rows()
    rows.pop(2)
    run, submitted = skip_run(rows)
    typed_skip_offer(run)
    rewards = run.state["autospire"]["rewards"]
    gold = rewards.pop(0)
    if fault == "another_card":
        rewards.append(dict(rewards[0], ref="extra-card", index=2))
    elif fault == "other_reward":
        rewards.append(gold)
    run.state["autospire"]["legal_actions"] = [
        action for action in run.state["autospire"]["legal_actions"]
        if action["tokens"] == ["leave_rewards"] or action["tokens"] == ["take_reward", rewards[0]["ref"]]
    ]
    if fault == "noop":
        def noop(actual, prefix, *, source_input):
            ordinal = run.input_order.mark_submitted(source_input, at_index=actual.index)
            submitted.append((prefix, source_input, ordinal))
        run.inputs.act = noop
    at(run, 2)
    if fault:
        with pytest.raises(ValueError, match="reward.*skip|declined reward set"):
            run.noncombat_inputs.submit_due(run)
        if fault != "noop":
            assert submitted == []
    else:
        run.noncombat_inputs.submit_due(run)
        run.noncombat_inputs.after_source(run)
        run.input_order.require_idle()
        assert [prefix[0] for prefix, _, _ in submitted] == ["leave_rewards"]


@pytest.mark.parametrize("late", [False, True])
def test_real_segment_consumes_reward_skip_before_next_room(monkeypatch, late):
    root = Path(__file__).parents[3]
    run, _ = skip_run(skipped_reward_rows(late=late))
    typed_skip_offer(run)
    before = run.state
    fixture = json.loads((root / "tests/fixtures/protocol/card-rewards.json").read_text())
    mapped = deepcopy(fixture["steps"][-1]["after"])
    mapped["replay_evidence"] = {}
    selected_ref = next(action["tokens"][1] for action in mapped["autospire"]["legal_actions"]
                        if action["tokens"][0] == "select_map_node")
    selected = next(node for node in mapped["autospire"]["map"] if node["ref"] == selected_ref)
    coord = f'{selected["col"]},{selected["row"]}'
    entered = deepcopy(mapped)
    entered["decision"] = "rest_site"
    entered["autospire"]["legal_actions"] = []
    calls, closed = [], []

    class Client:
        def __init__(self, engine):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            closed.append(True)

        def request(self, command):
            return before

        def submit(self, prefix, *, revision):
            calls.append(prefix)
            return mapped if prefix[0] == "leave_rewards" else entered

    monkeypatch.setattr(segment, "EngineClient", Client)
    rows = [dict(t="header", s=0, character="IRONCLAD", ascension=0, seed="skip-proof", replay_version=7),
            dict(run.logs[1], s=1)]
    if late:
        rows.append(dict(t="outcome", s=2, act=1, floor=2, decision_type="map_node",
                         decision_id=4, outcome="chosen", option_id=coord))
    rows.extend([dict(t="room_exit", s=len(rows), act=1, floor=2, kind="combat"),
                 dict(t="outcome", s=len(rows)+1, act=1, floor=2, decision_type="card_reward",
                      decision_id=3, outcome="skip")])
    result, samples = converter.convert(rows, root, include_noncombat=True)
    assert result.get("source_complete") and result["error"] == "missing terminal", result
    assert [prefix[0] for prefix in calls] == ["leave_rewards"] + (["select_map_node"] if late else [])
    assert all(item["effects_complete"] for item in result["input_order"])
    assert samples == []  # EOF alone does not publish provisional decisions.
    assert closed == [True]


def test_nested_all_card_decline_finishes_child_before_reward_completion():
    rows = [dict(t="room", s=0, act=1, floor=1, kind="event"),
            dict(t="decision", s=1, act=1, floor=1, decision_type="relic_reward", decision_id=2),
            dict(t="decision", s=2, act=1, floor=1, decision_type="card_reward",
                 decision_id=3, decline_available=True),
            dict(t="outcome", s=3, act=1, floor=1, decision_type="card_reward",
                 decision_id=3, outcome="skip"),
            dict(t="resolve", s=4, act=1, floor=1, reward_kind="RelicReward", decision_id=2)]
    run, submitted = skip_run(rows)
    typed_skip_offer(run)
    rewards = run.state["autospire"]["rewards"]
    rewards.pop(0)
    run.state["autospire"]["legal_actions"] = [
        action for action in run.state["autospire"]["legal_actions"]
        if action["tokens"] == ["leave_rewards"] or action["tokens"] == ["take_reward", rewards[0]["ref"]]
    ]
    parent = run.input_order.prepare(1, operation="take_reward", completion_index=4)
    run.input_order.mark_submitted(parent, at_index=1)
    run.noncombat_inputs.active.append(parent)
    run.noncombat_inputs.kinds[parent.key] = "relic"
    at(run, 3)
    run.noncombat_inputs.submit_due(run)
    run.noncombat_inputs.after_source(run)
    child = submitted[0][1]
    assert child.parent == parent.key
    assert run.input_order.pending() == (parent,)
    at(run, 4)
    run.noncombat_inputs.complete_effects(run)
    run.noncombat_inputs.after_source(run)
    run.input_order.require_idle()


def test_consuming_a_rest_result_does_not_assert_native_effects_are_complete():
    run, submitted = run_for([dict(t="rest", s=0, option="heal")])
    run.noncombat_inputs.execute(
        run, NoncombatInput("rest", 0, 0, 0), command(("choose_option", "fresh-choice"))
    )
    assert len(submitted) == 1
    run.noncombat_inputs.after_source(run)
    assert run.input_order.audit()[0]["source_consumed"]
    assert not run.input_order.audit()[0]["effects_complete"]
    run.noncombat_inputs.complete_effects(run)
    run.noncombat_inputs.after_source(run)
    run.input_order.require_idle()


def test_combat_selection_is_a_child_of_the_unfinished_card_input():
    rows = [dict(t="play", s=0, c=1), dict(t="pick", s=1, selector="human", cards=[])]
    run, _ = run_for(rows)
    parent = run.input_order.prepare(0)
    run.input_order.mark_submitted(parent, at_index=0)
    run.input_order.consume_source(parent, at_index=0)
    run.combat_inputs = CombatInputs(rows, run.input_order)
    run.combat_inputs.active.append((parent, "play"))
    run.state["round"] = 1
    at(run, 1)
    run.noncombat_inputs.execute(
        run, NoncombatInput("selection", 1, 1, 1), command(("select_cards", "finish"))
    )
    child = run.input_order.lookup(1, "select_cards")
    assert child.parent == parent.key
    run.noncombat_inputs.after_source(run)
    assert run.input_order.audit()[1]["effects_complete"]
    assert not run.input_order.audit()[0]["effects_complete"]


def test_relic_completion_uses_raw_index_when_sequence_numbers_repeat():
    run, _ = run_for(
        [
            dict(
                t="decision",
                s=0,
                decision_type="relic_reward",
                decision_id=4,
                options=[dict(option_id="ANCHOR")],
            ),
            dict(t="diagnostic", s=7),
            dict(t="resolve", s=7, reward_kind="RelicReward", decision_id=4, id="ANCHOR"),
        ]
    )
    plan = next(plan for plan in run.noncombat_inputs.plans if plan.kind == "relic")
    assert plan.source_index == 0 and plan.completion_index == 2


@pytest.mark.parametrize("heal_effect", [False, True])
def test_heal_submission_does_not_cross_a_closed_smith_decline(heal_effect):
    rows = [
        dict(t="room", kind="restsite"),
        dict(t="decision", decision_type="rest", decision_id=1),
        dict(t="decision", decision_type="deck_select_upgrade", decision_id=2,
             source="deck_select", decline_available=True),
        dict(t="pick", selector="human", n_picked=0, cards=[]),
        dict(t="outcome", decision_type="deck_select_upgrade", decision_id=2,
             outcome="decline", n_selected=0, selected_option_indices=[]),
        dict(t="hp", dst="player", src="heal", d=21, hp=30),
        dict(t="rest", option="heal", decision_id=1, mimicked=False),
    ]
    if not heal_effect:
        rows.pop(5)
    rows = [dict(row, s=index, act=2, floor=32) for index, row in enumerate(rows)]
    run, _ = run_for(rows)
    plan = next(plan for plan in run.noncombat_inputs.plans if plan.kind == "rest")
    assert plan.source_index == plan.completion_index == len(rows) - 1
    assert plan.submit_before == 5


def test_relic_completion_cannot_bind_across_a_room_boundary():
    run, _ = run_for(
        [
            dict(
                t="decision",
                s=0,
                decision_type="relic_reward",
                decision_id=4,
                options=[dict(option_id="ANCHOR")],
            ),
            dict(t="room", s=1),
            dict(t="resolve", s=2, reward_kind="RelicReward", decision_id=4, id="ANCHOR"),
        ]
    )
    assert all(plan.kind != "relic" for plan in run.noncombat_inputs.plans)


def test_duplicate_relic_completions_are_ambiguous():
    run, _ = run_for(
        [
            dict(
                t="decision",
                s=0,
                decision_type="relic_reward",
                decision_id=4,
                options=[dict(option_id="ANCHOR")],
            ),
            dict(t="resolve", s=1, reward_kind="RelicReward", decision_id=4, id="ANCHOR"),
            dict(t="resolve", s=2, reward_kind="RelicReward", decision_id=4, id="ANCHOR"),
        ]
    )
    with pytest.raises(ValueError, match="ambiguous relic reward completion"):
        run.noncombat_inputs.submit_due(run)


@pytest.mark.parametrize("fault", ["duplicate_completion", "invalid_sequence"])
def test_later_normalization_error_preserves_the_checked_prefix(monkeypatch, fault):
    root = Path(__file__).parents[3]
    before = json.loads((root / "tests/fixtures/protocol/noncombat.json").read_text())["steps"][0][
        "before"
    ]
    combat = json.loads((root / "tests/fixtures/replay/generated-card-states.json").read_text())[
        "frames"
    ]["before"]
    combat.pop("replay_evidence", None)
    after = deepcopy(combat)
    after["decision"] = "reward_screen"
    after.pop("round", None)
    choice = before["autospire"]["choices"][0]

    class Client:
        def __init__(self, engine):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def request(self, command):
            return before

        def submit(self, prefix, *, revision):
            return combat if prefix[0] == "choose_option" else after

    monkeypatch.setattr(segment, "EngineClient", Client)
    rows = [
        dict(t="header", s=0, character="REGENT", ascension=10, seed="test"),
        dict(t="outcome", s=1, outcome="chosen", decision_type="event", option_id=choice["kind"]),
        dict(
            t="combat_start",
            s=2,
            enemies=[
                dict(
                    cid=i,
                    id=enemy["kind"].split(".", 1)[1],
                    hp=combat["enemies"][i]["hp"],
                    max_hp=combat["enemies"][i]["max_hp"],
                )
                for i, enemy in enumerate(combat["autospire"]["enemies"])
            ],
        ),
        dict(t="end_turn", s=3, side="player"),
        dict(t="combat_end", s=4, result="victory"),
    ]
    if fault == "duplicate_completion":
        rows.extend(
            [
                dict(
                    t="decision",
                    s=5,
                    decision_type="relic_reward",
                    decision_id=4,
                    options=[dict(option_id="ANCHOR")],
                ),
                dict(t="resolve", s=6, reward_kind="RelicReward", decision_id=4, id="ANCHOR"),
                dict(t="resolve", s=7, reward_kind="RelicReward", decision_id=4, id="ANCHOR"),
            ]
        )
        expected = "ambiguous relic reward completion"
    else:
        rows.extend([dict(t="decision", s=5, decision_id=1), dict(t="diagnostic", s="invalid")])
        expected = "source input: invalid source sequence"
    result, samples = converter.convert(rows, root, include_noncombat=True)
    assert not result["success"] and result["error"] == expected, result
    assert [sample["action"][0] for sample in samples] == ["choose_option", "end_turn"]
    assert samples[0]["validation_scope"] == "following_checked_combat"


@pytest.mark.parametrize("initiator", ["event", "buy"])
@pytest.mark.parametrize("record_pick", [False, True])
def test_v7_native_prompt_keeps_the_input_open_and_owns_its_selection(
    monkeypatch, initiator, record_pick
):
    root = Path(__file__).parents[3]
    steps = json.loads((root / "tests/fixtures/protocol/noncombat.json").read_text())["steps"]
    before = deepcopy(steps[0 if initiator == "event" else 8]["before"])
    selecting = deepcopy(steps[6]["after"])
    card = next(card for card in selecting["autospire"]["cards"] if card["kind"] == "CARD.BASH")
    selecting["autospire"]["prompt"].update(
        min_select=1, max_select=1, candidates=[dict(ref=card["ref"], index=0)]
    )
    after = deepcopy(selecting)
    after["decision"] = "rest_site"
    after["autospire"]["prompt"] = None
    after["autospire"]["legal_actions"] = []
    if initiator == "event":
        choice = before["autospire"]["choices"][0]
        source = dict(
            t="outcome", s=1, outcome="chosen", decision_type="event", option_id=choice["kind"]
        )
        operation = "choose_option"
    else:
        choice = next(
            choice for choice in before["autospire"]["choices"] if choice["action"] == "buy_card"
        )
        source = dict(
            t="buy",
            s=1,
            kind="card",
            id=choice["kind"].split(".", 1)[1],
            cost_resource="gold",
            cost_current=choice["price"],
            gold_on_hand=before["player"]["gold"] - choice["price"],
        )
        selecting["player"]["gold"] = after["player"]["gold"] = source["gold_on_hand"]
        operation = "buy_card"

    class Client:
        def __init__(self, engine):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def request(self, command):
            return before

        def submit(self, prefix, *, revision):
            return selecting if prefix[0] == operation else after

    monkeypatch.setattr(segment, "EngineClient", Client)
    bindings = []
    original_act = segment.InputSubmission.act

    def observe_act(inputs, run, prefix, *, source_input, **options):
        bindings.append(source_input)
        return original_act(inputs, run, prefix, source_input=source_input, **options)

    monkeypatch.setattr(segment.InputSubmission, "act", observe_act)
    rows = [
        dict(t="header", s=0, replay_version=7, character="IRONCLAD", ascension=0, seed="test"),
        source,
    ]
    if record_pick:
        rows.append(
            dict(
                t="pick",
                s=2,
                selector="human",
                n_picked=1,
                cards=[dict(c=1, id="BASH", up=card["upgrade"])],
            )
        )
    result, _ = converter.convert(rows, root)
    parent = next(item for item in result["input_order"] if item["operation"] == operation)
    assert parent["source_consumed"]
    if record_pick:
        assert result["error"] == "missing terminal", result
        assert parent["effects_complete"]
        child = next(item for item in result["input_order"] if item["operation"] == "select_cards")
        assert child["effects_complete"] and child["ordinal"] > parent["ordinal"]
        assert bindings[1].parent == bindings[0].key
        # Audit completion order additionally proves the parent waited for the child.
        assert parent["finished_at"] == child["finished_at"] == 2
    else:
        assert result["error"] == "input order: unfinished source input", result
        assert not parent["effects_complete"]


@pytest.mark.parametrize(
    "obligation", ["bundle_select", "pending_selection_cause", "pending_energy_sets", "selections"]
)
def test_native_prompt_or_unconsumed_callback_blocks_noncombat_completion(obligation):
    run, _ = run_for([dict(t="buy", s=0)])
    run.noncombat_inputs.execute(
        run, NoncombatInput("buy", 0, 0, 0), command(("buy_card", "fresh-card"))
    )
    if obligation == "bundle_select":
        run.state["decision"] = obligation
    else:
        run.state["replay_evidence"] = {obligation: [dict(ref="unconsumed")]}
    run.noncombat_inputs.after_source(run)
    assert not run.input_order.audit()[0]["effects_complete"]
    run.state = {"decision": "shop"}
    run.noncombat_inputs.after_source(run)
    run.input_order.require_idle()


def test_map_completion_does_not_own_the_next_rooms_opening_draws():
    run, _ = run_for(
        [
            dict(t="outcome", s=0, decision_type="map_node", outcome="chosen", option_id="1,2"),
            dict(t="room", s=1, coord="1,2"),
        ]
    )
    run.noncombat_inputs.execute(
        run,
        NoncombatInput("outcome", 0, 0, 0),
        command(("select_map_node", "native-node"), operation="map"),
    )
    run.state = dict(
        decision="combat_play",
        round=1,
        replay_evidence=dict(drawn_cards=[dict(ref="opening-card", turn_start=True)]),
    )
    run.noncombat_inputs.after_source(run)
    run.input_order.require_idle()
    run.input_order.guard_source(1)
    assert run.drawn_cursor == 0
