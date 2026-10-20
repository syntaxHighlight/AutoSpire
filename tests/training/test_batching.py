"""Epoch planning preserves trajectories and matches the policy's Trace layout."""

import json
import random
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from encoding.prepared import PreparedSceneInput
from encoding.scene_input import SceneInputAdapter
from encoding.tensors import Vocabulary
from game.actions import ActionSpace
from game.observation import ObservationAdapter, Relation, integer
from policy.scene_trace import SceneTraceConfig, SceneTracePolicy, TraceStep
from training.batching import plan_epoch, trajectory_length


def _plan(indices: Sequence[int], lengths: Mapping[int, int], **settings: int
          ) -> tuple[tuple[tuple[int, ...], ...], ...]:
    options = dict(seed=7, batch_size=4, bucket_size=0, batch_tokens=0,
                   accumulation_steps=2, accumulation_tokens=0)
    options.update(settings)
    return plan_epoch(indices, lengths, **options)


@pytest.mark.parametrize('bucket_size', [0, 1, 7, 64])
@pytest.mark.parametrize('batch_size', [1, 4])
@pytest.mark.parametrize('batch_tokens', [0, 80])
@pytest.mark.parametrize('accumulation_tokens', [0, 100])
def test_epoch_coverage_budgets_and_update_boundaries(
    bucket_size: int, batch_size: int, batch_tokens: int, accumulation_tokens: int,
) -> None:
    indices = tuple(range(10, 41, 2))
    lengths = {index: 1 + index * index % 127 for index in indices}
    before = lengths.copy()
    plan = _plan(indices, lengths, bucket_size=bucket_size, batch_size=batch_size,
                 batch_tokens=batch_tokens, accumulation_tokens=accumulation_tokens)
    flat = [index for update in plan for batch in update for index in batch]
    assert sorted(flat) == list(indices)
    assert len(set(flat)) == len(indices)
    assert lengths == before
    for update_index, update in enumerate(plan):
        assert update
        for batch in update:
            assert 1 <= len(batch) <= batch_size
            padded = len(batch) * max(lengths[index] for index in batch)
            assert not batch_tokens or padded <= batch_tokens or len(batch) == 1
        if accumulation_tokens:
            tokens = sum(lengths[index] for batch in update for index in batch)
            last_tokens = sum(lengths[index] for index in update[-1])
            assert tokens - last_tokens < accumulation_tokens
            assert update_index == len(plan) - 1 or tokens >= accumulation_tokens
        else:
            assert 1 <= len(update) <= 2
            assert update_index == len(plan) - 1 or len(update) == 2


def test_disabled_bucketing_preserves_seeded_shuffle_and_fixed_partial_update() -> None:
    indices = list(range(11))
    lengths = {index: 1 + index for index in indices}
    expected = indices.copy()
    random.Random(7).shuffle(expected)
    global_state = random.getstate()
    plan = _plan(indices, lengths, batch_size=2, accumulation_steps=3)
    assert plan == (tuple(tuple(expected[i:i + 2]) for i in range(0, 6, 2)),
                    tuple(tuple(expected[i:i + 2]) for i in range(6, 11, 2)))
    assert indices == list(range(11))
    assert random.getstate() == global_state


@pytest.mark.parametrize('count', [0, 1, 10, 13])
@pytest.mark.parametrize('batch_size', [1, 2, 8])
@pytest.mark.parametrize('accumulation_steps', [1, 3])
def test_legacy_zero_budgets_match_old_shuffle_chunks_and_updates(
    count: int, batch_size: int, accumulation_steps: int,
) -> None:
    indices = list(range(count))
    shuffled = indices.copy()
    random.Random(7).shuffle(shuffled)
    batches = [tuple(shuffled[start:start + batch_size])
               for start in range(0, count, batch_size)]
    expected = tuple(tuple(batches[start:start + accumulation_steps])
                     for start in range(0, len(batches), accumulation_steps))
    assert plan_epoch(indices, dict.fromkeys(indices, 1), seed=7,
                      batch_size=batch_size, bucket_size=0, batch_tokens=0,
                      accumulation_steps=accumulation_steps, accumulation_tokens=0) == expected


def test_bucketing_sorts_local_windows_then_shuffles_completed_microbatches() -> None:
    indices = list(range(11))
    lengths = {index: 100 - index for index in indices}
    rng = random.Random(7)
    rng.shuffle(indices)
    windows = [tuple(sorted(indices[i:i + 4], key=lengths.__getitem__))
               for i in range(0, len(indices), 4)]
    rng.shuffle(windows)
    plan = _plan(list(range(11)), lengths, bucket_size=4, accumulation_steps=1)
    assert plan == tuple((window,) for window in windows)
    assert plan == _plan(list(range(11)), lengths, bucket_size=4, accumulation_steps=1)
    assert plan != _plan(list(range(11)), lengths, bucket_size=4,
                         accumulation_steps=1, seed=8)


def test_full_bucket_does_not_make_a_length_curriculum() -> None:
    lengths = {index: index + 1 for index in range(40)}
    plan = _plan(tuple(lengths), lengths, bucket_size=40, batch_size=1)
    order = [lengths[index] for update in plan for batch in update for index in batch]
    assert order != sorted(order)
    assert plan == _plan(tuple(lengths), lengths, bucket_size=40, batch_size=1)


def test_bucketing_reduces_padding() -> None:
    lengths = {index: 4 if index < 64 else 1000 for index in range(128)}
    indices = tuple(lengths)
    random_plan = _plan(indices, lengths)
    bucketed = _plan(indices, lengths, bucket_size=128)
    random_padding = sum(len(batch) * max(lengths[index] for index in batch)
                         for update in random_plan for batch in update)
    bucketed_padding = sum(len(batch) * max(lengths[index] for index in batch)
                           for update in bucketed for batch in update)
    assert bucketed_padding == sum(lengths.values())
    assert bucketed_padding < random_padding


def test_padded_budget_is_greedy_and_inclusive() -> None:
    # Seed 7 permutes [0, 1, 2] to [2, 0, 1]. Two unequal lengths cost 2*6,
    # not their unpadded sum of 10. Exactly 12 padded tokens must fit.
    lengths = {2: 4, 0: 6, 1: 6}
    assert _plan([0, 1, 2], lengths, batch_tokens=12) == (((2, 0), (1,)),)
    assert _plan([0, 1, 2], lengths, batch_tokens=11) == (((2,), (0,)), ((1,),))


def test_oversized_singleton_is_preserved_and_can_complete_an_update() -> None:
    lengths = {0: 5, 1: 6, 2: 101}
    plan = _plan([0, 1, 2], lengths, batch_tokens=10, accumulation_tokens=50)
    assert plan == (((2,),), ((0,), (1,)))
    assert lengths[plan[0][0][0]] == 101
    unlimited = _plan([0, 1, 2], lengths, batch_tokens=0)
    assert unlimited == (((2, 0, 1),),)


def test_token_accumulation_uses_unpadded_tokens_and_ignores_step_limit() -> None:
    lengths = {2: 4, 0: 6, 1: 6}
    plan = _plan([0, 1, 2], lengths, batch_size=2, batch_tokens=12,
                 accumulation_steps=1, accumulation_tokens=12)
    # First microbatch has 12 padded positions but only 10 real tokens.
    assert plan == (((2, 0), (1,)),)
    assert plan == _plan([0, 1, 2], lengths, batch_size=2, batch_tokens=12,
                         accumulation_steps=99, accumulation_tokens=12)


def test_exact_token_target_and_final_partial_flush() -> None:
    lengths = {index: 5 for index in range(5)}
    plan = _plan(tuple(lengths), lengths, batch_size=1, accumulation_tokens=10)
    assert tuple(len(update) for update in plan) == (2, 2, 1)


def test_empty_epoch() -> None:
    assert _plan((), {}) == ()


@pytest.mark.parametrize('name', ['batch_size', 'accumulation_steps'])
@pytest.mark.parametrize('value', [0, -1, True, 1.5, '2'])
def test_positive_settings_are_validated(name: str, value: int) -> None:
    with pytest.raises(ValueError, match=name):
        _plan((), {}, **{name: value})


@pytest.mark.parametrize('name', ['bucket_size', 'batch_tokens', 'accumulation_tokens'])
@pytest.mark.parametrize('value', [-1, True, 1.5, '2'])
def test_nonnegative_settings_are_validated(name: str, value: int) -> None:
    with pytest.raises(ValueError, match=name):
        _plan((), {}, **{name: value})


@pytest.mark.parametrize('seed', [True, 1.5, '2'])
def test_seed_is_an_integer(seed: int) -> None:
    with pytest.raises(ValueError, match='seed'):
        _plan((), {}, seed=seed)


@pytest.mark.parametrize('length', [0, -1, True, 1.5, '2'])
def test_lengths_must_be_positive_integers(length: int) -> None:
    with pytest.raises(ValueError, match='Trace length.*positive integer'):
        _plan([3], {3: length})


def test_missing_lengths_and_duplicate_indices_are_rejected() -> None:
    with pytest.raises(ValueError, match='missing Trace length.*3'):
        _plan([3], {})
    with pytest.raises(ValueError, match='duplicate trajectory indices'):
        _plan([3, 3], {3: 10})


def _fixture_step(name: str) -> TraceStep:
    raw = json.loads((Path(__file__).parents[1] / f'fixtures/protocol/{name}.json').read_text())
    before = raw['state'] if name == 'terminal' else raw['before']
    observation = ObservationAdapter(game_build='24724944', ascension=0).encode(before)
    if name != 'map':
        entities = tuple(e for e in observation.entities if e.entity_type != 'map_node')
        refs = {e.ref for e in entities}
        observation = replace(observation, entities=entities, relations=tuple(
            edge for edge in observation.relations if edge.source in refs and edge.target in refs))
    return TraceStep(observation, ActionSpace.from_response(before),
                     None if name == 'terminal' else tuple(raw['action']))


def _small_map() -> TraceStep:
    """Keep two real map records and a single legal action for cheap model checks."""
    step = _fixture_step('map')
    assert step.action is not None
    selected = step.action[1]
    other = next(e.ref for e in step.observation.entities
                 if e.entity_type == 'map_node' and e.ref != selected)
    observation = replace(step.observation, entities=tuple(
        e for e in step.observation.entities
        if e.entity_type in {'context', 'player'} or e.ref in {selected, other}
    ), relations=(Relation(selected, 'map_edge', other),))
    return replace(step, observation=observation,
                   space=ActionSpace('small-map', {step.action: step.space.commands[step.action]}))


@pytest.mark.parametrize('prepared', [False, True])
def test_map_aware_lengths_equal_actual_supervised_model_sequences(prepared: bool) -> None:
    mapped = _small_map()
    assert mapped.action is not None
    dynamic = replace(mapped, observation=replace(mapped.observation, entities=tuple(
        replace(e, numbers={**e.numbers, 'visited': integer(1), 'current': integer(1)})
        if e.entity_type == 'map_node' else e for e in mapped.observation.entities
    )))
    other = next(e.ref for e in mapped.observation.entities
                 if e.entity_type == 'map_node' and e.ref != mapped.action[1])
    renamed = replace(mapped, observation=replace(mapped.observation, entities=tuple(
        replace(e, ref='renamed') if e.ref == other else e
        for e in reversed(mapped.observation.entities)
    ), relations=(Relation(mapped.action[1], 'map_edge', 'renamed'),)))
    new_edges = replace(mapped, observation=replace(mapped.observation, relations=()))
    new_act = replace(mapped, observation=replace(mapped.observation, entities=tuple(
        replace(e, numbers={**e.numbers, 'act': integer(2)})
        if e.entity_type == 'context' else e for e in mapped.observation.entities
    )))
    new_kind = replace(mapped, observation=replace(mapped.observation, entities=tuple(
        replace(e, categories={'kind': 'RestSite'}) if e.ref == other else e
        for e in mapped.observation.entities
    )))
    # A temporarily absent map must not reset its last injected version.
    mapless = replace(mapped, observation=replace(mapped.observation, entities=tuple(
        replace(e, categories={**e.categories, 'phase': 'combat_play'})
        if e.entity_type == 'context' else e for e in mapped.observation.entities
        if e.entity_type != 'map_node'
    ), relations=()), action=('end_turn',),
        space=ActionSpace('mapless', {('end_turn',): {
            'cmd': 'action', 'action': 'end_turn', 'args': {},
        }}))
    selection = _fixture_step('card-selection')
    terminal = _fixture_step('terminal')
    trajectories: tuple[tuple[TraceStep, ...], ...] = (
        (mapped, dynamic, renamed, mapless, mapped),
        (mapped, new_edges, new_act, new_kind, mapped),
        (mapless, mapped, terminal),
        (selection, selection, terminal),
        (terminal,),
    )
    vocabulary = Vocabulary.from_observations(
        step.observation for trajectory in trajectories for step in trajectory)
    if prepared:
        def prepare(step: TraceStep) -> TraceStep:
            scene = SceneInputAdapter().encode(step.observation)
            return replace(step, scene=scene, prepared=PreparedSceneInput.from_scene(scene, vocabulary))

        trajectories = tuple(tuple(prepare(step) for step in row) for row in trajectories)
    torch.set_num_threads(2)
    model = SceneTracePolicy(SceneTraceConfig(
        vocabulary, dimension=8, heads=2, scene_layers=1, trace_layers=1, summary_tokens=3,
        trace_heads=2,
    )).eval()
    with torch.no_grad():
        memory = model.encode(trajectories)
        for index, trajectory in enumerate(trajectories):
            sequence, _ = model._sequence_row(memory, index, None)
            assert trajectory_length(trajectory) == len(sequence)
    assert trajectory_length(trajectories[0]) == 10
    assert trajectory_length(trajectories[1]) == 10
    assert trajectory_length(trajectories[2]) == 4
    assert trajectory_length(trajectories[4]) == 0


def test_empty_trajectory_has_zero_length() -> None:
    assert trajectory_length(()) == 0


def test_length_requires_supervised_actions_and_terminal_has_no_action() -> None:
    with pytest.raises(ValueError, match='supervision requires an action'):
        trajectory_length((replace(_small_map(), action=None),))
    with pytest.raises(ValueError, match='terminal state has no action'):
        trajectory_length((replace(_fixture_step('terminal'), action=('end_turn',)),))
