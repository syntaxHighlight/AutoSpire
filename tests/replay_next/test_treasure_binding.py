"""A consumed chest relic constrains construction, never independent playback."""
from types import SimpleNamespace

import pytest

from autospire.replay_next.alignment import SourceAlignment
from autospire.replay_next.candidates import BindingError, CompilationError
from autospire.replay_next.compilation.actions import SourceActions
from autospire.replay_next.initialization import content_candidates


def chest(awarded="PARRYING_SHIELD"):
    logs = [dict(t="decision", s=1, act=1, floor=10, decision_id=20,
                 decision_type="treasure", options=[dict(option_index=0, option_kind="relic",
                                                         option_id="AKABEKO")]),
            dict(t="outcome", s=2, act=1, floor=10, decision_id=20,
                 decision_type="treasure", outcome="select", option_id="AKABEKO",
                 selected_option_indices=[0])]
    frame = dict(autospire={}, context=dict(act=1, floor=10), replay_evidence=dict(
        treasure_receipt_version=1, treasure_receipt=dict(floor=10,
            offered=["RELIC." + awarded], awarded=["RELIC." + awarded],
            phases=["generated", "normal_rewards_completed", "extra_rewards_completed", "relics_obtained"])))
    session = SimpleNamespace(logs=logs, executor=SimpleNamespace(frame=frame, parent=None),
                              alignment=SourceAlignment(logs),
                              room_position=lambda event: (event['act'], event['floor']))
    return SourceActions(session), logs[-1], frame


def test_consumed_treasure_relic_reports_initialization_conflict():
    actions, event, _ = chest()
    with pytest.raises(BindingError) as raised:
        actions.outcome(event, 1)
    assert raised.value.initialization_domains == {"relic"}


def test_matching_treasure_receipt_needs_no_additional_action():
    actions, event, _ = chest("AKABEKO")
    actions.outcome(event, 1)


@pytest.mark.parametrize('problem', ['missing', 'version', 'old_floor', 'incomplete', 'empty', 'pending', 'other_room'])
def test_unusable_treasure_receipt_does_not_search_initialization(problem):
    actions, event, frame = chest()
    evidence = frame['replay_evidence']
    receipt = evidence['treasure_receipt']
    if problem == 'missing':
        evidence.pop('treasure_receipt')
    elif problem == 'version':
        evidence['treasure_receipt_version'] = 99
    elif problem == 'old_floor':
        receipt['floor'] = 9
    elif problem == 'incomplete':
        receipt['phases'] = ['generated']
    elif problem == 'empty':
        receipt['awarded'] = []
    elif problem == 'pending':
        actions.session.executor.parent = 'pending'
    else:
        frame['context']['floor'] = 11
    with pytest.raises(BindingError) as raised:
        actions.outcome(event, 1)
    assert raised.value.initialization_domains == set()


@pytest.mark.parametrize('selected,model', [([], 'AKABEKO'), ([0, 0], 'AKABEKO'), ([0], 'OTHER')])
def test_ambiguous_source_treasure_is_not_an_initialization_conflict(selected, model):
    actions, event, _ = chest()
    event.update(selected_option_indices=selected, option_id=model)
    with pytest.raises(CompilationError):
        actions.outcome(event, 1)


def test_relic_candidates_revisit_tied_event_assumptions_without_new_members():
    locked = ("EVENT1_EPOCH", "NECROBINDER3_EPOCH", "NECROBINDER5_EPOCH", "RELIC1_EPOCH")
    survivor = ["EVENT2_EPOCH", "NECROBINDER6_EPOCH", "RELIC4_EPOCH"]
    candidates = content_candidates(locked, "relic", "Necrobinder", [survivor])
    assert candidates == [tuple(sorted([*survivor, "NECROBINDER5_EPOCH"]))]
