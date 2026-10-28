"""Train/eval and shared passes use the same physical parameter accounting."""

from dataclasses import replace

import mlx.core as mx

from encoding.vocabulary import Vocabulary
from game.observation import Entity, Number, Observation
from policy.mlx_config import MLXPolicyConfig
from policy.mlx_model import MLXPolicy
from policy.parameters import parameter_metadata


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
    assert shared['unfolded_logical_parameters'] > report['unfolded_logical_parameters']
    model.eval()
    assert parameter_metadata(model) == report
    model.scene.freeze()
    frozen = parameter_metadata(model, target=repeated)
    assert frozen['total_parameters'] == report['total_parameters']
    assert frozen['trainable_parameters'] < report['trainable_parameters']
    assert frozen['target_parameters'] == report['total_parameters']
    model.set_dtype(mx.bfloat16)
    reduced = parameter_metadata(model)
    assert reduced['total_parameters'] == report['total_parameters']
    assert reduced['parameter_bytes'] * 2 == report['parameter_bytes']
