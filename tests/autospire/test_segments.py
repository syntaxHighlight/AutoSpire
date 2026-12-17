"""Real native trajectory boundaries and actor history across synchronous GAE updates."""

import asyncio
from pathlib import Path
from threading import get_ident

import pytest

from autospire.engine import RunTarget
from autospire.engine.rust_session import _library_filename
from autospire.engine.session import EngineOptions
from autospire.rollouts.recipe_collection import RecipeCollector, recipe_vocabulary
from autospire.rollouts.segments import HISTORY_PREFIX, SegmentCollector


def test_native_gae_segments_hold_game_but_rebuild_actor_history() -> None:
    repository = Path(__file__).resolve().parents[2]
    fork = Path("vendor/spire-sim")
    if not (repository / fork / "target/campaign/release" / _library_filename()).is_file():
        pytest.skip("compiled libspire_native not present")

    event_thread = get_ident()

    class Actor:
        def __init__(self) -> None:
            self.observations = {}
            self.finished = []
            self.primed = []

        async def prime_histories(self, histories):
            assert not self.observations
            self.primed.append(histories)

        def choose_sync(self, run_id, decision, steps, seed, publish_prefix, *, character):
            assert get_ident() != event_thread
            self.observations.setdefault(run_id, []).append((decision, len(steps), seed))
            if decision.routes.choice is None:
                return 0, None, 0.
            prefix = publish_prefix((), None)
            while isinstance(token := prefix.legal[0], int):
                prefix = publish_prefix(prefix.selection, token)
            return 0, prefix.selection if token == "submit" else None, 0.

        def finish(self, run_id):
            self.finished.append(run_id)

    async def exercise():
        async with RecipeCollector(EngineOptions(fork=fork, repository=repository), 2, critic_inputs=True) as collector:
            vocabulary = recipe_vocabulary(await collector.load_catalog())
            await collector.bind_critic_vocabulary(vocabulary)
            async with SegmentCollector(
                collector, vocabulary, concurrency=2, decision_budget=7, training_seed=443, debug_validation=True,
            ) as segments:
                actors = Actor(), Actor()
                first = await segments.collect(
                    actors[0], round_index=1, horizon=5, targets=iter([RunTarget("Silent", 0), RunTarget("Defect", 0)]),
                )
                second = await segments.collect(
                    actors[1], round_index=3, horizon=6, targets=iter([RunTarget("Ironclad", 0)] * 2),
                )
                assert len(first) == 2 and len(second) == 4
                assert not actors[0].primed
                assert actors[1].primed == [[(part.run_id, part.steps) for part in first]]
                for slot, part in enumerate(first):
                    end, more = second[2 * slot:2 * slot + 2]
                    assert part.run_id == end.run_id != more.run_id
                    assert part.character == end.character != more.character
                    assert part.seed == end.seed != more.seed
                    assert [len(p.steps) for p in (part, end, more)] == [5, 2, 4]
                    assert part.steps[-1].after is part.next_decision is end.steps[0].decision
                    assert part.next_critic_inputs is end.critic_inputs[0]
                    assert part.score == end.critic_credit[0].score_before
                    assert end.history_prefix == part.steps[-HISTORY_PREFIX:]
                    assert not more.history_prefix
                    assert all(p.outcome is None and p.next_decision is not None for p in (part, end, more))
                    assert not part.budget_exhausted and end.budget_exhausted and not more.budget_exhausted
                    old, new = (a.observations[part.run_id] for a in actors)
                    assert [i for _, i, _ in old + new] == list(range(7))
                    assert len({key for _, _, key in old + new}) == 7
                    assert [d for d, _, _ in old + new] == [step.decision for step in (*part.steps, *end.steps)]
                assert len(actors[0].finished) == 2 and len(actors[1].finished) == 4
            # All held games must have released their engine leases.
            async with asyncio.timeout(2):
                await collector.bind_critic_vocabulary(vocabulary)

    asyncio.run(exercise())
