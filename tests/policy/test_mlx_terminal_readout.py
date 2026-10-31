"""SUBS carry-over reaches complete actions in ordinary and compiled sessions."""

from dataclasses import replace

import mlx.core as mx
import pytest

from policy.action_layout import ActionLayout
from policy.mlx_execution import configure_execution
from policy.mlx_session import PolicySession
from tests.policy.test_mlx_policy import decision, model_for


@pytest.mark.parametrize('compiled', [False, True])
@pytest.mark.parametrize('sample', [False, True])
def test_session_keeps_a_legal_visible_action_despite_unsupervised_endpoint_logits(
        monkeypatch: pytest.MonkeyPatch, compiled: bool, sample: bool) -> None:
    step = decision()
    model = model_for(step)
    model.policy_config = replace(model.policy_config, flow_steps=2)
    if compiled:
        configure_execution(model, 'global')
    layout = ActionLayout.from_structure(step.space.structure)
    action = ('end_turn',)
    target = layout.target(action)
    features = model.decision_features(step.observation, step.space)
    prepared = model.prepare_flow(features)
    capacity = prepared.arrays[8].shape[1]
    local = mx.array([(*target, *((-1,) * (capacity - len(target))))])
    forced = prepared.adapter.encode(local)[0, :len(target)]
    namespaces, identities = prepared.arrays[11][forced], prepared.arrays[12][forced]
    key = mx.random.key(4)
    addressed = []
    for _ in range(3):
        key, draw = mx.random.split(key)
        addressed.append(mx.stack([draw[0] ^ namespaces.astype(mx.uint32),
                                   draw[1] ^ identities.astype(mx.uint32)], axis=-1))
    forced_keys = mx.stack(addressed)

    def controlled_draw(*, low: float, high: float, shape: tuple[int, ...],
                        key: mx.array) -> mx.array:
        # Randomness is the system boundary: after round one every field is
        # visible and already forms a legal command. Raw visible logits have
        # received no loss at this state and must not override it at round two.
        own = mx.any(mx.all(forced_keys == key[None, None, :], axis=-1), axis=0)
        return mx.pad(own.astype(mx.float32), [(0, shape[0] - len(target))])

    monkeypatch.setattr(mx.random, 'uniform', controlled_draw)
    session = PolicySession(model, seed=4)
    actual, score = session.sample(step.observation, step.space) if sample else (
        session.act(step.observation, step.space), mx.array(0.))
    assert actual == action
    assert float(score) == 0.
    assert session.history_length == 1 and session.event_count == 2


@pytest.mark.parametrize(('minimum', 'maximum', 'cancelable'), [
    (0, 0, False), (0, 2, False), (1, 2, False), (2, 2, True), (2, 2, False)])
def test_ordered_projection_minimizes_visible_edits_against_exhaustive_oracle(
        minimum: int, maximum: int, cancelable: bool) -> None:
    from itertools import permutations, product

    import numpy as np

    from game.actions import ActionSpace, CardSelection
    from policy.action_layout import ProjectionDiagnostics
    from policy.mlx_flow import terminal_scores

    space = ActionSpace('copy-oracle', {}, CardSelection(
        {'card-a': 7, 'card-b': 2}, minimum, maximum, cancelable, 'ordered'))
    layout = ActionLayout.from_structure(space.structure)
    actions = [('select_cards', *selected, 'finish')
               for count in range(maximum + 1)
               if count >= minimum or count == 0 and cancelable
               for selected in permutations(('card-a', 'card-b'), count)]
    targets = [layout.target(action) for action in actions]
    # Exhaust every possible noisy selected/END/PAD configuration, including
    # duplicate references and END before a later known reference or PAD.
    states = [(0, *values) for values in product(
        *(tuple(range(len(domain))) + (-1,) for domain in layout.domains[1:]))]
    logits = mx.array([[-.3, 0., 0., 0.], [-1., -5., -2., -3.],
                       [-2., -1., -4., -3.], [-5., -4., -1., -2.]])[:len(layout.roles)]
    valid = np.zeros(logits.shape, dtype=np.bool_)
    for slot, domain in enumerate(layout.domains):
        valid[slot, :len(domain)] = True
    scores = terminal_scores(mx.broadcast_to(logits, (len(states), *logits.shape)),
                             mx.array(states), mx.broadcast_to(mx.array(valid),
                                                              (len(states), *logits.shape)))
    for state, score in zip(states, scores, strict=True):
        expected = min(sum(value != -1 and value != clean
                           for value, clean in zip(state, target, strict=True))
                       for target in targets)
        events: list[ProjectionDiagnostics] = []
        action, value = layout.project(score, beam_width=1, visible=state,
                                       on_projection=events.append)
        actual = sum(value != -1 and value != clean for value, clean in zip(
            state, layout.target(action), strict=True))
        assert actual == expected, (state, action, expected)
        assert events[0].visible_edits == expected
        assert bool(mx.isfinite(value))
        space.command(action, revision=space.revision)


def test_projection_rejects_an_all_infinite_legal_completion_instead_of_silent_argmax() -> None:
    from game.observation import ProtocolError

    step = decision()
    layout = ActionLayout.from_structure(step.space.structure)
    scores = mx.full((len(layout.roles), max(map(len, layout.domains))), -float('inf'))
    with pytest.raises(ProtocolError, match='finite'):
        layout.project(scores)
