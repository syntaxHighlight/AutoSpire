"""A small real-engine seam check; no imitation artifact or long training required."""

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import torch

from autospire.encoding.tensors import Vocabulary
from autospire.game.engine import EngineClient
from autospire.policy.model import PolicyConfig, PolicyModel
from autospire.training.rl.actor import ActorCritic
from autospire.training.rl.rollout import CHARACTERS, GameSession


@pytest.mark.integration
@pytest.mark.skipif(not os.environ.get('AUTOSPIRE_ENGINE'), reason='local engine not configured')
def test_five_real_engines_start_and_submit_batched_policy_actions():
    torch.set_num_threads(2)
    sessions = [GameSession(lambda: EngineClient(Path(os.environ['AUTOSPIRE_ENGINE'])))
                for _ in CHARACTERS]
    try:
        with ThreadPoolExecutor(max_workers=len(sessions)) as pool:
            starts = [pool.submit(session.start, character, 'rl-integration-42')
                      for session, character in zip(sessions, CHARACTERS)]
            for job in starts:
                job.result()
            prepared = [session.prepare() for session in sessions]
            observations, spaces = zip(*prepared)
            actor = ActorCritic(PolicyModel(PolicyConfig(
                vocabulary=Vocabulary.from_observations(observations), dimension=16,
                encoder_layers=1, decoder_layers=1, heads=2,
            )))
            choices = actor.sample_many(observations, spaces)
            actual, _, _ = actor.evaluate_actions(
                observations, spaces, [choice[0] for choice in choices])
            torch.testing.assert_close(actual.detach(), torch.tensor([c[1] for c in choices]))
            jobs = [pool.submit(session.apply, pair[0], pair[1], choice[0], choice[1], choice[2])
                    for session, pair, choice in zip(sessions, prepared, choices)]
            for job in jobs:
                row = job.result()
                assert not row.terminated
            assert [s.character for s in sessions] == list(CHARACTERS)
            assert all(len(s.actions) == 1 for s in sessions)
    finally:
        for session in sessions:
            session.close()
