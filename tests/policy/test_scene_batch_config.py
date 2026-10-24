"""Scene grouping budgets are runtime options, not model weight configuration."""

import json
from collections.abc import Sequence
from pathlib import Path

import pytest

from encoding.arrays import ArraySceneInput
from encoding.owner_layout import prepare_owner_layout
from encoding.scene_input import SceneInput
from encoding.tensors import Vocabulary
from game.actions import ActionSpace
from game.observation import ObservationAdapter
from policy import scene_trace
from policy.scene_trace import SceneTraceConfig, SceneTracePolicy, TraceStep, array_trace_step
from training.config import parse_args
from training.model_setup import configure_model_runtime, model_config


def _step() -> TraceStep:
    raw = json.loads((Path(__file__).parents[1] /
                      'fixtures/protocol/card-selection.json').read_text())
    observation = ObservationAdapter(game_build='24724944', ascension=0).encode(raw['before'])
    return TraceStep(observation, ActionSpace.from_response(raw['before']), tuple(raw['action']))


def test_runtime_configuration_reaches_scene_batcher_without_changing_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    step = _step()
    vocabulary = Vocabulary.from_observations([step.observation])
    args = parse_args([
        '--set', f'data.dataset={tmp_path}', '--set', 'runtime.scene_batching.max_scenes=3',
        '--set', 'runtime.scene_batching.max_entity_slots=1234',
        '--set', 'runtime.scene_batching.max_attention_cells=56789',
    ])
    model = SceneTracePolicy(SceneTraceConfig(
        vocabulary, dimension=16, heads=2, scene_layers=1, trace_layers=1,
        summary_tokens=2, scene_loops=1, trace_loops=1, trace_heads=2,
    ))
    initial_keys = tuple(model.state_dict())
    configure_model_runtime(model, args)
    assert (model.scene_batch_size, model.scene_entity_slots,
            model.scene_attention_cells) == (3, 1234, 56789)
    assert tuple(model.state_dict()) == initial_keys
    assert 'scene_batch_size' not in model.policy_config.to_dict()
    assert 'scene_entity_slots' not in model.policy_config.to_dict()
    assert 'scene_attention_cells' not in model.policy_config.to_dict()

    original = scene_trace._scene_batches
    observed: list[dict[str, int]] = []
    observed_counts: list[tuple[int, ...]] = []

    def capture(scenes: Sequence[SceneInput | ArraySceneInput], *, summary_tokens: int = 1,
                heads: int = 1, max_scenes: int = 32, entity_slots: int = 8192,
                attention_cells: int = 4194304,
                counts: Sequence[int] | None = None) -> tuple[tuple[int, ...], ...]:
        assert counts is not None
        observed_counts.append(tuple(counts))
        observed.append(dict(summary_tokens=summary_tokens, heads=heads, max_scenes=max_scenes,
                             entity_slots=entity_slots, attention_cells=attention_cells))
        return original(scenes, summary_tokens=summary_tokens, heads=heads,
                        max_scenes=max_scenes, entity_slots=entity_slots,
                        attention_cells=attention_cells, counts=counts)

    monkeypatch.setattr(scene_trace, '_scene_batches', capture)
    model.encode([[step]])
    assert observed == [{
        'summary_tokens': 2, 'heads': 2, 'max_scenes': 3,
        'entity_slots': 1234, 'attention_cells': 56789,
    }]
    array_step = array_trace_step(step, vocabulary)
    layout = prepare_owner_layout(array_step.array_scene, vocabulary,
                                  referenced_refs=step.space.structure.references)
    assert observed_counts == [(layout.interaction_count,)]


def test_model_config_does_not_depend_on_scene_batching_args(tmp_path: Path) -> None:
    step = _step()
    vocabulary = Vocabulary.from_observations([step.observation])
    default_args = parse_args(['--set', f'data.dataset={tmp_path}'])
    changed_args = parse_args([
        '--set', f'data.dataset={tmp_path}', '--set', 'runtime.scene_batching.max_scenes=2',
        '--set', 'runtime.scene_batching.max_entity_slots=1024',
        '--set', 'runtime.scene_batching.max_attention_cells=10000',
    ])
    assert model_config(default_args, vocabulary) == model_config(changed_args, vocabulary)
