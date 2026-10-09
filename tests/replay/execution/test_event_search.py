"""Event ambiguity is resolved by fresh engine replays and later source evidence."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

from autospire.game.actions import ActionSpace
from autospire.replay.execution import converter, segment

FIXTURES = Path(__file__).parents[2] / "fixtures/protocol"


def event_search(monkeypatch, *, mode="unique", indices=(None,), limit=32,
                 execution_failure=None, failure_choice=0):
    initial = deepcopy(json.loads((FIXTURES / "noncombat.json").read_text())["steps"][0]["before"])
    template = initial["autospire"]["choices"][0]
    original_hp = initial["player"]["hp"]
    expected_path = (1,) if len(indices) == 1 else (0, 1) if indices[0] == 0 else (1, 0)
    expected_hp = original_hp - sum(
        (index + 1) * choice for index, choice in enumerate(expected_path)
    )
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
            replay_version=7,
            character="IRONCLAD",
            ascension=0,
            seed="event-search",
            potions=[
                dict(id=potion["kind"].split(".", 1)[1])
                for potion in initial["autospire"]["potions"]
            ],
        ),
        dict(t="gold", s=1, gold=initial["player"]["gold"]),
    ]
    for page, index in enumerate(indices):
        # Two distinct source array positions deliberately share the recorder's
        # sequence value. Search sites must distinguish those input positions.
        rows.append(
            dict(
                t="decision",
                s=2,
                decision_id=10 + page,
                decision_type="event",
                options=[
                    dict(option_index=position, option_id=template["kind"], selectable=True)
                    for position in range(2)
                ],
            )
        )
        row = dict(
            t="outcome",
            s=2,
            decision_id=10 + page,
            decision_type="event",
            outcome="chosen",
            option_id=template["kind"],
        )
        if index is not None:
            row["option_index"] = index
        rows.append(row)
    rows.append(
        dict(
            t="end",
            s=3,
            terminal_reason="left_run",
            capture_status="complete",
            is_game_over=False,
            hp=expected_hp,
            max_hp=initial["player"]["max_hp"],
            final_deck=[
                dict(id=card["kind"].split(".", 1)[1], up=card["upgrade"])
                for card in initial["autospire"]["cards"]
                if card["zone"] == "deck"
            ],
            final_relics=[
                relic["kind"].split(".", 1)[1] for relic in initial["autospire"]["relics"]
            ],
        )
    )
    source = deepcopy(rows)
    clients, submissions, executions = [], [], []

    class Client:
        def __init__(self, engine):
            self.number = len(clients)
            clients.append(self)
            self.state = deepcopy(initial)
            self.path = []
            self.closed = False
            self.offer()

        def offer(self):
            page = len(self.path)
            choices = [
                dict(
                    template,
                    index=index,
                    enabled=True,
                    ref=f"fresh-{self.number}-page-{page}-reverse-{1 - index}",
                )
                for index in range(2)
            ]
            self.state["autospire"]["choices"] = choices
            self.state["autospire"]["legal_actions"] = [
                dict(
                    tokens=["choose_option", choice["ref"]],
                    command=dict(
                        cmd="action",
                        action="choose_option",
                        args=dict(option_index=choice["index"]),
                    ),
                )
                for choice in choices
            ]

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.closed = True

        def request(self, command):
            return self.state

        def submit(self, prefix, *, revision):
            space = ActionSpace.from_response(self.state)
            space.command(prefix, revision=revision)
            choice = next(
                choice
                for choice in self.state["autospire"]["choices"]
                if choice["ref"] == prefix[1]
            )
            if execution_failure is not None and choice['index'] == failure_choice:
                raise execution_failure
            self.path.append(choice["index"])
            submissions.append((self.number, len(self.path) - 1, choice["index"], prefix[1]))
            self.state = deepcopy(self.state)
            if len(self.path) < len(indices):
                self.offer()
            else:
                self.state["decision"] = "map_select"
                self.state["autospire"]["choices"] = []
                self.state["autospire"]["legal_actions"] = []
                self.state["player"]["hp"] = (
                    expected_hp
                    if mode == "multiple"
                    else expected_hp - 9
                    if mode == "none"
                    else original_hp
                    - sum((index + 1) * choice for index, choice in enumerate(self.path))
                )
            return self.state

    original_segment = segment._convert_segment

    def observe_segment(*args, **kwargs):
        execution = original_segment(*args, **kwargs)
        executions.append(execution)
        return execution

    monkeypatch.setattr(segment, "EngineClient", Client)
    monkeypatch.setattr(segment, "_convert_segment", observe_segment)
    result, samples = converter.convert(rows, Path("."), include_noncombat=True, search_limit=limit)
    assert rows == source
    assert clients and all(client.closed for client in clients)
    assert len({ref for _, _, _, ref in submissions}) == len(submissions)
    return result, samples, clients, submissions, executions


@pytest.mark.parametrize('failure', [
    pytest.param('engine', id='timeout'), pytest.param('protocol', id='protocol'),
    pytest.param('os', id='os'), pytest.param('runtime', id='unexpected'),
    pytest.param('key', id='missing-field'), pytest.param('json', id='invalid-json'),
])
@pytest.mark.parametrize('failing_choice', [0, 1])
def test_execution_failure_stops_search_unless_a_path_was_already_accepted(
    monkeypatch, failure, failing_choice
):
    from autospire.game.engine import EngineError
    from autospire.game.wire import ProtocolError

    failures = {
        'engine': EngineError('engine response timed out'),
        'protocol': ProtocolError('invalid native response'),
        'os': OSError('native process unavailable'),
        'runtime': RuntimeError('unexpected implementation failure'),
        'key': KeyError('native field'),
        'json': json.JSONDecodeError('invalid response', '', 0),
    }
    result, samples, clients, _, executions = event_search(
        monkeypatch, mode='multiple', execution_failure=failures[failure],
        failure_choice=failing_choice,
    )
    if failing_choice == 0:
        assert result['input_search']['status'] == 'execution_error'
        assert result['input_search']['execution_error']['type'] == type(failures[failure]).__name__
        assert result['input_search']['solutions'] == 0
        assert samples == [] and result['actions'] == executions[0][0]['actions']
        assert not result.get('recording_end')
    else:
        assert result['input_search']['status'] == 'feasible'
        assert result['input_search']['attempts'] == 1
        assert result['recording_end'] and len(samples) == 1
    assert all(client.closed for client in clients)


@pytest.mark.parametrize("mode,status", [("unique", "feasible"), ("none", "no_solution")])
def test_later_terminal_hp_resolves_event_choice_or_proves_no_solution(monkeypatch, mode, status):
    result, samples, clients, submitted, executions = event_search(monkeypatch, mode=mode)
    assert result["input_search"]["status"] == status, [row[0].get("error") for row in executions]
    assert len(clients) == 3 and [choice for _, _, choice, _ in submitted] == [0, 1]
    if status == "feasible":
        assert result["recording_end"] and len(samples) == 1
        assert samples[0]["action"] == ["choose_option", submitted[-1][-1]]
        assert executions[1][0]["error"] == "terminal HP mismatch"
    else:
        assert samples == [] and result["actions"] == []
        assert result["error"] == "event option mismatch"
        assert all(execution[0]["error"] == "terminal HP mismatch" for execution in executions[1:])


def test_explicit_event_index_uses_one_engine_without_search(monkeypatch):
    result, samples, clients, submitted, _ = event_search(monkeypatch, indices=(1,))
    assert result["recording_end"] and "input_search" not in result
    assert len(clients) == 1 and len(samples) == 1
    assert [choice for _, _, choice, _ in submitted] == [1]


@pytest.mark.parametrize(
    "mode,limit,status", [("multiple", 32, "feasible"), ("unique", 1, "exhausted")]
)
def test_first_path_is_accepted_but_exhaustion_retains_first_execution_prefix(
    monkeypatch, mode, limit, status
):
    result, samples, _, submitted, executions = event_search(
        monkeypatch, mode=mode, indices=(0, None), limit=limit
    )
    assert result["input_search"]["status"] == status, [row[0].get("error") for row in executions]
    if status == "feasible":
        assert result["recording_end"] and len(samples) == 2
        assert result["input_search"]["attempts"] == 1
        return
    assert result["actions"] == executions[0][0]["actions"]
    assert len(result["actions"]) == 1 and result["actions"][0]["action"] == "choose_option"
    assert samples == [] and not result.get("recording_end")
    assert result["error"] == "event option mismatch"
    assert any(page == 1 for _, page, _, _ in submitted)


def test_nested_event_search_distinguishes_positions_with_repeated_source_sequences(monkeypatch):
    result, samples, clients, submitted, executions = event_search(
        monkeypatch, indices=(None, None)
    )
    assert result["input_search"]["status"] == "feasible", [row[0].get("error") for row in executions]
    assert result["recording_end"] and len(samples) == 2
    assert [sample["sequence"] for sample in samples] == [2, 2]
    accepted = [sample["action"][1] for sample in samples]
    accepted_rows = [row for row in submitted if row[-1] in accepted]
    assert [choice for _, _, choice, _ in accepted_rows] == [1, 0]
    assert len({client for client, _, _, _ in accepted_rows}) == 1
    assert len(clients) > 3
