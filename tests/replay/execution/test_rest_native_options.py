"""Recorded rest options use native legality without a converter option list."""

import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from autospire.replay.execution.rest_navigation import RestNavigationExecution


def rest_run(option):
    fixture = Path(__file__).parents[2] / 'fixtures/protocol/noncombat.json'
    state = deepcopy(json.loads(fixture.read_text())['steps'][1]['before'])
    choice = state['autospire']['choices'][0]
    choice['kind'] = option.upper()
    state['autospire']['choices'] = [choice]
    state['autospire']['legal_actions'] = [
        action for action in state['autospire']['legal_actions']
        if action['tokens'] == ['choose_option', choice['ref']]
    ]

    def check(ok, message):
        if not ok:
            raise ValueError(message)

    return SimpleNamespace(state=state, check=check, started_rest=None), choice


@pytest.mark.parametrize('option', ['lift', 'dig', 'kindle', 'hatch', 'clone'])
def test_recorded_rest_option_uses_enabled_legal_native_choice(option):
    run, choice = rest_run(option)
    commands = list(RestNavigationExecution.start_rest_option(run, option))
    assert [command.prefix for command in commands] == [('choose_option', choice['ref'])]
    assert run.started_rest == option


@pytest.mark.parametrize('fault,message', [
    ('unknown', 'missing native rest option lift'),
    ('disabled', 'disabled or mismatched visible choice'),
    ('illegal', 'missing native rest option lift'),
])
def test_unavailable_rest_option_fails_before_yielding_a_command(fault, message):
    run, choice = rest_run('lift')
    if fault == 'unknown':
        choice['kind'] = 'HEAL'
    elif fault == 'disabled':
        choice['enabled'] = False
    else:
        run.state['autospire']['legal_actions'] = []
    commands = []
    with pytest.raises(ValueError, match=message):
        for command in RestNavigationExecution.start_rest_option(run, 'lift'):
            commands.append(command)
    assert commands == []
    assert run.started_rest is None
