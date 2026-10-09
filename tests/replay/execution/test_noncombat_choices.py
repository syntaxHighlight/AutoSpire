"""Only source-constrained, currently legal native choices become search sites."""

import json
from collections import Counter
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

import autospire.replay.execution.converter as converter
import autospire.replay.execution.segment as segment
from autospire.replay.execution.event_navigation import EventNavigationExecution
from autospire.replay.execution.input_order import InputOrder
from autospire.replay.execution.noncombat_inputs import (
    NoncombatInput,
    NoncombatInputs,
    candidate_key,
)
from autospire.replay.execution.rewards import RewardsExecution
from autospire.replay.recovery.input_search import InputAmbiguity, SearchAttempt, activate

FIXTURES = Path(__file__).parents[2] / "fixtures/protocol"


def frame(name, index):
    return deepcopy(json.loads((FIXTURES / name).read_text())["steps"][index]["before"])


def legal(operation, item):
    argument = {
        "take_reward": "reward_index",
        "buy_card": "card_index",
        "choose_option": "option_index",
        "select_card_reward": "card_index",
        "discard_potion": "potion_index",
    }[operation]
    return dict(
        tokens=[operation, item["ref"]],
        command=dict(cmd="action", action=operation, args={argument: item["index"]}),
    )


def run_for(state, row):
    row = dict(t="diagnostic", s=0, **row)

    def check(ok, message):
        if not ok:
            raise ValueError(message)

    run = SimpleNamespace(
        state=state,
        e=row,
        logs=[row],
        index=0,
        seq=0,
        recorder_version=7,
        check=check,
        checks=Counter(),
        started_rewards={},
        reward_offer_history=[],
        current_room=None,
        selection_offers={},
        consumed_reward_instances=set(),
        reward_instance_epoch=0,
        event_choice=None,
        completed_event_navigation=None,
        architect_dialogues=[],
        architect_proceeds=[],
        neow_choice=None,
        resources=SimpleNamespace(expected_potions=Counter(), pending_book_shop_heal=None),
        bind_event_card_reward=lambda *args: False,
        event_reward_scope=lambda: False,
        cards=lambda zone: [card for card in state["autospire"]["cards"] if card["zone"] == zone],
    )
    return run


def ambiguity(generator):
    attempt = SearchAttempt()
    with activate(attempt), pytest.raises(InputAmbiguity) as error:
        next(generator)
    assert attempt.request is error.value
    return error.value.candidate_keys


def gold_run(refs=("z-native", "a-native")):
    state = frame("card-rewards.json", 0)
    template = next(reward for reward in state["autospire"]["rewards"] if reward["kind"] == "gold")
    rewards = [dict(template, ref=ref, index=index, amount=11) for index, ref in enumerate(refs)]
    state["autospire"]["rewards"] = rewards
    state["autospire"]["legal_actions"] = [legal("take_reward", reward) for reward in rewards]
    state["replay_evidence"] = {}
    return run_for(state, dict(reward_kind="GoldReward", gold=11))


def test_reward_candidate_keys_follow_public_positions_across_fresh_guids():
    first = gold_run()
    second = gold_run(("new-a", "new-z"))
    keys = ambiguity(RewardsExecution.input_reward(first))
    assert keys == ambiguity(RewardsExecution.input_reward(second))
    assert [key[0] for key in keys] == [0, 1]
    assert all("native" not in str(key) for key in keys)


def test_reward_matching_intersects_amount_and_current_legal_actions():
    run = gold_run()
    rewards = run.state["autospire"]["rewards"]
    rewards[0]["amount"] = 60
    run.state["autospire"]["legal_actions"] = [legal("take_reward", rewards[1])]
    assert next(RewardsExecution.input_reward(run)).prefix == ("take_reward", rewards[1]["ref"])
    run = run_for(run.state, dict(reward_kind="GoldReward", gold=60))
    with pytest.raises(ValueError, match="reward mismatch"):
        next(RewardsExecution.input_reward(run))


def test_buy_price_filters_duplicates_before_search_and_ignores_illegal_stock():
    state = frame("noncombat.json", 3)
    template = state["autospire"]["choices"][0]
    choices = [
        dict(template, ref=f"choice-{index}", index=index, price=price)
        for index, price in enumerate((10, 20, 20))
    ]
    state["autospire"]["choices"] = choices
    state["autospire"]["legal_actions"] = [legal("buy_card", choice) for choice in choices[:2]]
    run = run_for(
        state,
        dict(
            kind="card", id=template["kind"].split(".", 1)[1], cost_resource="gold", cost_current=20
        ),
    )
    assert next(RewardsExecution.input_buy(run)).prefix == ("buy_card", "choice-1")
    run = run_for(state, dict(
        kind="card", id=template["kind"].split(".", 1)[1],
        cost_resource="gold", cost_current=30,
    ))
    with pytest.raises(ValueError, match="shop price mismatch"):
        next(RewardsExecution.input_buy(run))


def event_run():
    state = frame("noncombat.json", 0)
    template = state["autospire"]["choices"][0]
    choices = [
        dict(template, ref=f"event-{index}", index=index, enabled=index != 2) for index in range(3)
    ]
    state["autospire"]["choices"] = choices
    state["autospire"]["legal_actions"] = [legal("choose_option", choice) for choice in choices[:2]]
    return run_for(state, dict(decision_type="event", option_id=template["kind"]))


def test_event_missing_index_can_search_only_enabled_legal_candidates():
    run = event_run()
    keys = ambiguity(EventNavigationExecution.input_outcome(run))
    assert [key[0] for key in keys] == [0, 1]
    run = event_run()
    run.e["option_index"] = 1
    assert next(EventNavigationExecution.input_outcome(run)).prefix == ("choose_option", "event-1")
    run = event_run()
    run.e["option_index"] = 2
    with pytest.raises(ValueError, match="event option mismatch"):
        next(EventNavigationExecution.input_outcome(run))


def test_absent_event_option_is_rejected_before_unrelated_native_references():
    run = event_run()
    run.e["option_id"] = "NOT_ON_THIS_PAGE"
    run.state["autospire"]["legal_actions"][0]["tokens"][1] = "invalid-native-ref"
    with pytest.raises(ValueError, match="event option mismatch"):
        next(EventNavigationExecution.input_outcome(run))


def test_matching_event_option_still_requires_valid_native_references():
    run = event_run()
    run.state["autospire"]["legal_actions"][0]["tokens"][1] = "invalid-native-ref"
    with pytest.raises(ValueError, match="invalid visible choice reference"):
        next(EventNavigationExecution.input_outcome(run))


def card_run():
    state = frame("card-rewards.json", 2)
    template = next(card for card in state["autospire"]["cards"] if card["zone"] == "offer")
    cards = [
        dict(template, ref=f"offer-{index}", kind="CARD.BASH", upgrade=upgrade)
        for index, upgrade in enumerate((0, 1))
    ]
    state["autospire"]["cards"] = [
        card for card in state["autospire"]["cards"] if card["zone"] != "offer"
    ] + cards
    options = [dict(ref=card["ref"], index=index) for index, card in enumerate(cards)]
    state["autospire"]["prompt"]["candidates"] = options
    state["autospire"]["legal_actions"] = [
        legal("select_card_reward", option) for option in options
    ]
    return run_for(state, dict(id="BASH", c=7)), cards


def test_card_choice_without_index_uses_kind_upgrade_and_legality_before_search():
    run, _ = card_run()
    assert [key[0] for key in ambiguity(RewardsExecution.input_card_reward(run))] == [0, 1]
    run, _ = card_run()
    run.e["up"] = 1
    assert next(RewardsExecution.input_card_reward(run)).prefix == ("select_card_reward", "offer-1")
    run, _ = card_run()
    run.e.update(up=1, option_index=0)
    with pytest.raises(ValueError, match="card reward mismatch"):
        next(RewardsExecution.input_card_reward(run))


def test_source_reward_instance_ambiguity_is_not_a_search_site():
    run, cards = card_run()
    offer = dict(
        decision_type="card_reward",
        options=[
            dict(
                option_kind="card",
                option_id="BASH",
                up=card["upgrade"],
                instance_id=7,
                option_index=index,
            )
            for index, card in enumerate(cards)
        ],
    )
    run.e["decision_id"] = 1
    run.selection_offers[1] = offer
    attempt = SearchAttempt()
    with activate(attempt), pytest.raises(ValueError, match="card reward instance mismatch"):
        next(RewardsExecution.input_card_reward(run))
    assert attempt.request is None


def test_card_reward_group_duplicates_are_native_choices_after_offer_filtering():
    run = gold_run()
    rewards = run.state["autospire"]["rewards"]
    for reward in rewards:
        reward.update(kind="card", model_id="none", amount=None)
    run.e = dict(t="acquire", s=0, id="BASH", source="reward")
    run.state["replay_evidence"] = {"reward_offers": [
        {"ref": reward["ref"], "cards": [{"kind": "CARD.BASH", "upgrade": 0}]}
        for reward in rewards
    ]}
    assert [key[0] for key in ambiguity(RewardsExecution.input_card_reward(run))] == [0, 1]


def test_relic_offer_native_duplicates_use_public_reward_positions():
    run = gold_run()
    for reward in run.state["autospire"]["rewards"]:
        reward.update(kind="relic", model_id="RELIC.ANCHOR", amount=None)
    run.e = dict(
        t="decision",
        s=0,
        n_presented=1,
        n_selectable=1,
        options=[dict(option_kind="relic", option_id="ANCHOR", presented=True, selectable=True)],
    )
    inputs = NoncombatInputs(run.logs, InputOrder(run.logs))
    plan = NoncombatInput("relic", 0, 0, 0)
    assert [key[0] for key in ambiguity(inputs._relic(run, plan))] == [0, 1]


def test_potion_discard_uses_recorded_slot_and_current_legal_commands():
    state = frame("noncombat.json", 0)
    template = dict(kind="POTION.BLOCK_POTION", usage="CombatOnly", target_type="Self")
    potions = [dict(template, ref=f"potion-{index}", index=index) for index in range(2)]
    state["autospire"]["potions"] = potions
    state["autospire"]["legal_actions"] = [legal("discard_potion", potion) for potion in potions]
    model = template["kind"].split(".", 1)[1]
    run = run_for(state, dict(id=model))
    run.resources.expected_potions[model] = 2
    inputs = NoncombatInputs(run.logs, InputOrder(run.logs))
    assert [key[0] for key in ambiguity(inputs._potion_discard(run))] == [0, 1]
    run = run_for(state, dict(id=model, potion_index=1))
    run.resources.expected_potions[model] = 2
    inputs = NoncombatInputs(run.logs, InputOrder(run.logs))
    assert next(inputs._potion_discard(run)).prefix == ("discard_potion", "potion-1")
    state["autospire"]["legal_actions"] = []
    run = run_for(state, dict(id=model, potion_index=1))
    run.resources.expected_potions[model] = 2
    inputs = NoncombatInputs(run.logs, InputOrder(run.logs))
    with pytest.raises(ValueError, match="ambiguous potion discard"):
        next(inputs._potion_discard(run))


def test_candidate_without_index_uses_original_public_list_position():
    first, second = dict(ref="z", kind="same"), dict(ref="a", kind="same")
    assert candidate_key(second, [first, second], "kind") == (1, "same")


@pytest.mark.parametrize(
    "mode,limit,status",
    [("unique", 32, "feasible"), ("multiple", 32, "feasible"), ("unique", 1, "exhausted")],
)
def test_converter_search_replays_fresh_reward_candidates_and_keeps_one_validated_branch(
    monkeypatch, mode, limit, status
):
    initial = gold_run().state
    original_gold = initial["player"]["gold"]
    initial["replay_evidence"] = {
        key: []
        for key in (
            "generated_cards",
            "drawn_cards",
            "played_cards",
            "selections",
            "spawned_enemies",
        )
    }
    rows = [
        dict(
            t="header",
            s=0,
            character="IRONCLAD",
            ascension=0,
            seed="search-reward",
            potions=[
                dict(id=potion["kind"].split(".", 1)[1])
                for potion in initial["autospire"]["potions"]
            ],
        ),
        dict(t="gold", s=1, gold=original_gold),
        dict(t="resolve", s=2, reward_kind="GoldReward", gold=11),
        dict(t="gold", s=3, gold=original_gold + 11),
        dict(
            t="end",
            s=4,
            terminal_reason="left_run",
            capture_status="complete",
            is_game_over=False,
            hp=initial["player"]["hp"],
            max_hp=initial["player"]["max_hp"],
            final_deck=[
                dict(id=card["kind"].split(".", 1)[1], up=card["upgrade"])
                for card in initial["autospire"]["cards"]
                if card["zone"] == "deck"
            ],
            final_relics=[
                relic["kind"].split(".", 1)[1] for relic in initial["autospire"]["relics"]
            ],
        ),
    ]
    original_rows = deepcopy(rows)
    clients, submitted, executions = [], [], []

    class Client:
        def __init__(self, engine):
            self.number = len(clients)
            clients.append(self)
            self.state = deepcopy(initial)
            rewards = self.state["autospire"]["rewards"]
            for reward in rewards:
                reward["ref"] = f"fresh-{self.number}-{1 - reward['index']}"
            self.state["autospire"]["legal_actions"] = [
                legal("take_reward", reward) for reward in rewards
            ]
            self.closed = False

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.closed = True

        def request(self, command):
            return self.state

        def submit(self, action, *, revision):
            chosen = next(
                reward
                for reward in self.state["autospire"]["rewards"]
                if reward["ref"] == action[1]
            )
            submitted.append((self.number, chosen["index"], action[1]))
            after = deepcopy(self.state)
            rewards = [
                reward for reward in after["autospire"]["rewards"] if reward["ref"] != chosen["ref"]
            ]
            for index, reward in enumerate(rewards):
                reward["index"] = index
            after["autospire"]["rewards"] = rewards
            after["autospire"]["legal_actions"] = [
                legal("take_reward", reward) for reward in rewards
            ]
            # The later recorded gold snapshot and terminal validation rule
            # out the first native outcome, after proving reward consumption.
            after["player"]["gold"] += 11 if mode == "multiple" or chosen["index"] == 1 else 12
            return after

    monkeypatch.setattr(segment, "EngineClient", Client)
    original_segment = segment._convert_segment

    def observe_segment(*args, **kwargs):
        execution = original_segment(*args, **kwargs)
        executions.append(execution[0])
        return execution

    monkeypatch.setattr(segment, "_convert_segment", observe_segment)
    result, samples = converter.convert(rows, Path("."), include_noncombat=True, search_limit=limit)
    assert rows == original_rows
    assert result["input_search"]["status"] == status, [
        execution.get("error") for execution in executions
    ]
    assert all(client.closed for client in clients)
    assert len({number for number, _, _ in submitted}) == len(submitted)
    if status == "feasible":
        assert result["recording_end"] and len(samples) == 1, result
        assert [index for _, index, _ in submitted] == ([0] if mode == "multiple" else [0, 1])
        assert samples[0]["action"] == ["take_reward", submitted[-1][2]]
        assert result["input_search"]["solutions"] == 1
        if mode == "unique":
            assert executions[1]["error"] == "gold mismatch"
    else:
        assert samples == [] and result["error"] == "reward mismatch", result
        assert not result.get("recording_end")
        assert result["input_search"]["solutions"] == 0
