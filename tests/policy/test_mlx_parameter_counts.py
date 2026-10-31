"""Train/eval and shared passes use the same physical parameter accounting."""

import argparse
from dataclasses import replace

import mlx.core as mx

from encoding.vocabulary import Vocabulary
from game.observation import Entity, Number, Observation
from policy.mlx_config import MLXPolicyConfig
from policy.mlx_model import MLXPolicy
from policy.parameters import parameter_metadata
from training.model_setup import configure_model_runtime, parameter_report
from training.optimizers import build_optimizers


def test_shared_passes_mode_freezing_and_target_counts_are_separate() -> None:
    enemy = Entity('enemy:0', 'enemy', {'kind': 'MONSTER.TEST'},
                   {key: Number(value) for key, value in
                    (('hp', 10), ('max_hp', 10), ('block', 0), ('position', 0))})
    vocabulary = Vocabulary.from_observations((Observation('24724944', 'autospire-v1', (enemy,), ()),))
    config = MLXPolicyConfig(dimension=16, scene_heads=4, trace_dimension=16,
                             trace_loops=1, flow_dimension=16, flow_heads=4)
    model = MLXPolicy(vocabulary, config)
    repeated = MLXPolicy(vocabulary, replace(config, trace_loops=4))
    report = parameter_metadata(model)
    shared = parameter_metadata(repeated)
    assert report['total_parameters'] == shared['total_parameters']
    assert isinstance(shared['unfolded_logical_parameters'], int)
    assert isinstance(report['unfolded_logical_parameters'], int)
    assert shared['unfolded_logical_parameters'] > report['unfolded_logical_parameters']
    model.eval()
    assert parameter_metadata(model) == report
    model.scene.freeze()
    frozen = parameter_metadata(model, target=repeated)
    assert frozen['total_parameters'] == report['total_parameters']
    assert isinstance(frozen['trainable_parameters'], int)
    assert isinstance(report['trainable_parameters'], int)
    assert frozen['trainable_parameters'] < report['trainable_parameters']
    assert frozen['target_parameters'] == report['total_parameters']
    args = argparse.Namespace(precision='bf16', scene_batch_size=2, scene_entity_slots=64,
                              optimizer='adamw', lr=.001, weight_decay=.01)
    configure_model_runtime(model, args)
    reduced = parameter_report(model, build_optimizers(model, args))
    assert all(value.dtype == mx.float32 for value in model.parameter_arrays().values())
    assert model.compute_dtype == mx.bfloat16
    assert reduced['total_parameters'] == report['total_parameters']
    assert reduced['parameter_bytes'] == report['parameter_bytes']
    precision = reduced['precision_policy']
    assert isinstance(precision, dict)
    assert precision['parameter_dtypes'] == ['mlx.core.float32']
    assert precision['backbone_compute'] == 'mlx.core.bfloat16'


def test_scene_repeats_only_unfold_query_blocks_and_preserve_physical_parameters() -> None:
    vocabulary = Vocabulary.from_observations(())
    config = MLXPolicyConfig(dimension=16, scene_heads=4, trace_dimension=16,
                             scene_repeats=1, trace_loops=1, flow_dimension=16, flow_heads=4)
    model = MLXPolicy(vocabulary, config)
    repeated = MLXPolicy(vocabulary, replace(config, scene_repeats=3))
    report, shared = parameter_metadata(model), parameter_metadata(repeated)
    assert report['total_parameters'] == shared['total_parameters']
    assert report['parameter_bytes'] == shared['parameter_bytes']
    assert report['modules'] == shared['modules']
    assert model.parameter_arrays().keys() == repeated.parameter_arrays().keys()
    stack = sum(value.size for name, value in model.parameter_arrays().items()
                if name.startswith('scene.layers.'))
    total = report['total_parameters']
    assert isinstance(total, int)
    assert shared['unfolded_logical_parameters'] == total + 2 * stack
    assert shared['scene_query_layers'] == 4
    assert shared['scene_repeats'] == 3 and shared['scene_effective_layers'] == 12
