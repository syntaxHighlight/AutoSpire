"""Standalone checkpoint evaluation uses the training panels without touching the learner."""

import asyncio
import json
from pathlib import Path

import pytest
from test_online_training import _VICTORY, _base_fields, _default_model_config, _install_stub_collector

from autospire.cli import main
from autospire.config import TrainingConfig
from autospire.engine import RunTarget
from autospire.rollouts.recipe_collection import RecipeEpisode, _Attempt
from autospire.rollouts.trajectory import NativeMilestones
from autospire.training.dashboard import RunStore
from autospire.training.online import train_configured_online


def test_eval_checkpoint_uses_fixed_panels_and_leaves_store_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    experiment, store, output = (tmp_path / name for name in ("train", "store", "eval"))
    calls: list[tuple[str, int | None, str, str]] = []

    async def capture(seed: str, run_id: str, policy_id: str, target: RunTarget | None) -> _Attempt:
        assert target is not None
        calls.append((target.character, target.ascension, seed, policy_id))
        progress = NativeMilestones((16, 16, 14), (1, 1, 1))
        episode = RecipeEpisode(run_id, (), (), _VICTORY, progress, target.ascension or 0, policy_id)
        return _Attempt({"seed": seed, "stop": "terminal"}, episode)

    _install_stub_collector(monkeypatch, checkpoints=experiment / "checkpoints", eval_attempt=capture)
    asyncio.run(train_configured_online(
        _default_model_config(), TrainingConfig.from_json(_base_fields()), experiment,
        emit=lambda _: None, checkpoint_store=store,
    ))
    (store / "round-2").mkdir()  # Unfinished upload.
    before = {file: file.stat().st_mtime_ns for file in store.rglob("*")}
    args = ["eval", "R1", "--checkpoint-store", str(store), "--ascension", "3", "--seed-prefix", "test-", "--count", "2",
            "--character", "Silent", "--character", "Ironclad"]
    assert main([*args, "--output", str(output)]) == 0
    summary = json.loads((output / "summary.json").read_text())
    assert summary["round"] == 1
    assert summary["policy_seed"] == 0
    assert summary["seeds"] == ["TEST-01", "TEST-02"]
    assert sorted(calls) == [
        (name, 3, seed, summary["policy_id"])
        for name in ("Ironclad", "Silent") for seed in summary["seeds"]
    ]
    events = [json.loads(line) for line in (output / "events.jsonl").read_text().splitlines()]
    assert [event["wins"] for event in events if event["type"] == "rloo_evaluation"] == [2, 2]
    assert RunStore(output).list_runs()[0]["eval_count"] == 1
    assert main([*args, "--output", str(output)]) == 1  # An existing result cannot be overwritten.
    assert {file: file.stat().st_mtime_ns for file in store.rglob("*")} == before
    assert len(calls) == 4

    greedy_out = tmp_path / "eval-greedy"
    assert main([*args, "--output", str(greedy_out), "--greedy"]) == 0
    greedy_summary = json.loads((greedy_out / "summary.json").read_text())
    assert summary["greedy"] is False
    assert greedy_summary["greedy"] is True


def test_greedy_root_and_prefix_sampling_picks_argmax() -> None:
    import torch
    from test_recipe_critic import _decode, _rows

    from autospire import public_decision_pb as wire
    from autospire.torch_model.recipe_policy import RecipePolicy

    torch.manual_seed(7)
    model = RecipePolicy(8, 8, operations=("end", "play"), roles=())
    frame = _decode(
        _rows(0, 1, 2),
        wire.RecipeRouteDomain(actions=[
            wire.RecipeActionRoute(operation="end"),
            wire.RecipeActionRoute(
                operation="play", command_ordinal=1,
                choice=wire.RecipeChoiceRoute(command_ordinal=1, rows=[1, 2], maximum=2, cancelable=True),
            ),
        ]),
        sections=(("context", 1), ("combat", 1), ("enemies", 1)),
    )
    prepared = model.prepare_decision(frame)
    decision = model.decisions((prepared,), (None,))[0]
    expected_root = int(decision.root_log_probs.argmax().item())
    # Greedy must ignore RNG key and always return the argmax action with exact log-prob.
    for key in (0, 1, 999_999):
        ordinals, logps = model.sample_roots_arrays((decision,), (key,), greedy=True)
        assert int(ordinals[0].item()) == expected_root
        assert float(logps[0].item()) == pytest.approx(float(decision.root_log_probs[expected_root].item()))

    legal = (0, 1, "cancel")
    ctx = model._choice_context(decision, 1)
    prefix_lps = model._prefix_log_probs(ctx, (), legal)
    expected_prefix = legal[int(prefix_lps.argmax().item())]
    for key in (0, 42, 123_456):
        token, lp = model.sample_prefixes_host(((decision, 1, (), legal, key),), greedy=True)[0]
        assert token == expected_prefix
        assert lp == pytest.approx(float(prefix_lps[legal.index(expected_prefix)].item()))
