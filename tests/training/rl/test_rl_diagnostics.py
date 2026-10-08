import random
from decimal import Decimal

import torch

from autospire.game.observation import Entity, Number, Observation
from autospire.training.rl.diagnostics import fixed_diagnostics, inspect_fixed, pack, unpack
from autospire.training.rl.rollout import ParallelCollector
from tests.training.rl.test_rl_policy import actor_fixture
from tests.training.rl.test_rollout import FixtureEngine, game_actor


def test_fixed_probe_preserves_modes_rng_gradients_and_does_not_compile():
    actor, observations, _, _ = actor_fixture()
    actor.train()
    def forbidden_backend(graph, inputs):
        raise AssertionError('diagnostic hooks must not trigger compilation')
    actor.policy.encoder.compile(backend=forbidden_backend)
    actor.policy.decoder.compile(backend=forbidden_backend)
    cpu_rng, python_rng = torch.get_rng_state().clone(), random.getstate()
    values, health = inspect_fixed(actor, observations[:2])
    assert values == [0, 0]
    assert actor.training and actor.policy.training
    assert torch.equal(cpu_rng, torch.get_rng_state()) and python_rng == random.getstate()
    assert all(p.grad is None for p in actor.parameters())
    assert any('max_abs_difference' in key for key in health)
    assert not actor.policy.encoder.layer[-1]._forward_hooks


def test_fixed_samples_survive_new_rollouts_and_report_critic_drift(tmp_path):
    actor = game_actor()
    collector = ParallelCollector(FixtureEngine, num_envs=2, seed=42)
    path = tmp_path / 'probe.json'
    try:
        batch = collector.collect(actor, 4)
        initial = fixed_diagnostics(actor, batch, path=path, samples=2, seed=42, anchor_round=0)
        original = path.read_bytes()
        assert initial['samples'] == 2 and initial['value_drift_rms'] == 0
        with torch.no_grad():
            actor.value_head[-1].bias.fill_(2)
        changed = fixed_diagnostics(actor, [], path=path, samples=2, seed=999, anchor_round=50)
        assert changed['value_drift_rms'] == 2 and changed['anchor_round'] == 0
        assert path.read_bytes() == original
    finally:
        collector.close()


def test_probe_serialization_preserves_decimal_and_availability():
    from autospire.game.numbers import Availability
    obs = Observation('24724944', 'autospire-v1', (Entity('x', 'effect', {}, {
        'amount': Number(Decimal('12.3400')),
        'optional': Number(None, Availability.NOT_APPLICABLE),
    }),), ())
    assert unpack(pack(obs)) == obs
