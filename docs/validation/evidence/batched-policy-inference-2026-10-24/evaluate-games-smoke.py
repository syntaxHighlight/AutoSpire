from __future__ import annotations

import json
import os
from pathlib import Path

import torch

from encoding.tensors import Vocabulary
from game.engine import EngineClient
from game.observation import ObservationAdapter
from policy.scene_trace import SceneTraceConfig, SceneTracePolicy
from tests.policy.test_policy_session import _step
from training.evaluation import (
    EvaluationConfig, _native_batch, evaluate_games, evaluation_engine_identity, evaluation_games,
)

ENGINE = Path(os.environ['AUTOSPIRE_ENGINE'])
OUT = Path('/tmp/autospire-evaluate-games-batch-smoke')


def main() -> None:
    if not torch.backends.mps.is_available():
        raise RuntimeError('MPS unavailable')
    # Obtain a small but engine-backed vocabulary and catalog for this bounded
    # two-game run. The evaluator starts separate games and policy sessions.
    seeds = evaluation_games(EvaluationConfig(characters=('IRONCLAD',), games_per_character=2, seed=199))
    seed_observations = []
    for job in seeds:
        with EngineClient(ENGINE, timeout=30, allow_debug=True) as probe:
            raw_start = probe.request({'cmd': 'start_run', 'character': 'IRONCLAD', 'ascension': 0, 'seed': job.seed, 'lang': 'eng'})
            seed_observations.append(ObservationAdapter(game_build='24724944', ascension=0).encode(raw_start))
    with EngineClient(ENGINE, timeout=30, allow_debug=True) as probe:
        probe.request({'cmd': 'start_run', 'character': 'Ironclad', 'seed': 'batch-eval-vocab'})
        probe.request({'cmd': 'set_player', 'hp': 1000, 'max_hp': 1000,
                       'deck': ['STRIKE_IRONCLAD'] * 6 + ['DEFEND_IRONCLAD'] * 6})
        catalog = probe.request({'cmd': 'autospire_catalog'})
        raw = probe.request({'cmd': 'enter_room', 'type': 'combat',
                             'encounter': 'SHRINKER_BEETLE_WEAK'})
    observation = ObservationAdapter(game_build='24724944', ascension=0).encode(raw)
    vocabulary = Vocabulary.from_observations(
        [observation, *seed_observations, _step('map').observation, _step('card-selection').observation]
    ).with_catalog(catalog)
    torch.manual_seed(191)
    model = SceneTracePolicy(SceneTraceConfig(
        vocabulary, dimension=16, heads=2, trace_heads=2, summary_tokens=2,
        scene_layers=1, trace_layers=1, scene_loops=1, trace_loops=1,
        max_trace_tokens=32, max_action_tokens=64,
    )).to('mps').eval()
    model.inference_precision = 'bf16'
    model.set_compilation_targets(['scene', 'action_encoder', 'query_head'])
    config = EvaluationConfig(
        characters=('IRONCLAD',), games_per_character=2, workers=2, batch_size=2,
        max_actions=4, max_seconds=60, engine_timeout=30,
        precision='bf16', decision_mode='sample', seed=199,
    )
    batch_sizes = []

    def batch(sessions, observations, spaces, sample):
        batch_sizes.append(len(sessions))
        try:
            return _native_batch(sessions, observations, spaces, sample)
        except Exception:
            for observation in observations:
                print('DEBUG_CHOICE_CATEGORIES', [entity.categories for entity in observation.entities if entity.entity_type == 'choice'])
            raise

    report = evaluate_games(
        model, config, engine=ENGINE, output_dir=OUT,
        checkpoint_identity='bounded-real-engine-batch-smoke',
        training_seed_hashes=frozenset(), training_player_groups=frozenset(),
        engine_identity=evaluation_engine_identity(ENGINE), batch_decision=batch,
    )
    result = {
        'evaluation_complete': report.complete,
        'metrics': report.metrics(),
        'games': [{'character': row.character, 'seed': row.seed,
                   'outcome': row.outcome, 'actions': row.actions,
                   'seconds': row.seconds, 'error': row.error}
                  for row in report.results],
        'actual_policy_batch_sizes': batch_sizes,
        'config': {'workers': config.workers, 'batch_size': config.batch_size,
                   'max_actions': config.max_actions, 'precision': config.precision,
                   'decision_mode': config.decision_mode},
    }
    target = Path('/tmp/autospire-evaluate-games-batch-smoke.json')
    target.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
    print(target)


if __name__ == '__main__':
    main()
