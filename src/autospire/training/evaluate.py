"""Read-only evaluation of the newest published policy, independent of curriculum progress."""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

from autospire.config import ModelConfig, TrainingConfig, integer, normalize_seed, read_config
from autospire.engine import RunTarget
from autospire.engine.session import EngineOptions
from autospire.json_types import JSONObject, JSONValue
from autospire.rollouts.recipe_collection import recipe_vocabulary
from autospire.storage import RestoredCheckpoint
from autospire.torch_model.recipe_policy import RecipePolicy
from autospire.torch_model.recipe_runtime import RecipeActor, recipe_policy
from autospire.training import TRANSIENT_TRAINING_EVENT_TYPES
from autospire.training._support import Emit, _configure_memory, _write_json
from autospire.training.checkpoint import _WEIGHTS, _load_arrays, verify_checkpoint_compatibility
from autospire.training.checkpoint_store import _require_distinct, latest_complete_checkpoint
from autospire.training.online import _evaluate_recipes, _PolicyVersion, _target_batch_width


async def evaluate_checkpoint(
    store: Path | RestoredCheckpoint, output: Path, *, characters: list[str] | None, ascension: int,
    seed_prefix: str, count: int, emit: Emit, greedy: bool = False,
) -> None:
    from autospire.rollouts.recipe_collection import RecipeCollector

    if isinstance(store, Path):
        store = RestoredCheckpoint(latest_complete_checkpoint(store), store)
    _require_distinct(store.configuration_directory, output)
    metadata = store.metadata
    model_config = ModelConfig.from_json(metadata.model_configuration)
    fields = read_config(store.training_path)
    # Keep both game and action sampling seeds fixed across policies.
    fields["trainingSeed"] = 0
    fields["evaluation"] = {"everyRounds": 1, "seeds": {"prefix": seed_prefix, "count": count}}
    if characters is not None:
        fields["rolloutCharacters"] = list(characters)
    config = TrainingConfig.from_json(fields)
    assert config.evaluation is not None
    seeds = [normalize_seed(seed) for seed in cast(list[str], config.evaluation["seeds"])]
    targets = [RunTarget(name, ascension) for name in config.rollout_characters]
    concurrency = min(integer(fields, "rolloutConcurrency"), len(seeds) * len(targets))
    version = _PolicyVersion(
        metadata.completed_rounds, metadata.optimizer_updates,
        metadata.online_policy_id or f"round-{metadata.completed_rounds}",
    )
    output.mkdir(parents=True)
    _configure_memory()
    engine = EngineOptions.from_config(config.engine)
    async with RecipeCollector(engine, concurrency=concurrency, critic_inputs=True) as collector:
        vocabulary = recipe_vocabulary(await collector.load_catalog())
        move_id, move_count = await collector.bind_critic_vocabulary(vocabulary)
        verify_checkpoint_compatibility(metadata, vocabulary={
            "recipeVocabularyID": vocabulary.message.vocabulary_id, "tableSize": vocabulary.table_size,
            "criticMoveVocabularyID": move_id, "criticMoveCount": move_count,
        })

        def load_policy() -> RecipePolicy:
            model = recipe_policy(vocabulary.table_size, model_config, critic_move_count=move_count)
            return model.load_weights(_load_arrays(metadata.directory / _WEIGHTS))

        async with RecipeActor(
            load_policy, width=min(_target_batch_width(fields, concurrency), concurrency), concurrency=concurrency,
            wait_seconds=integer(fields, "rolloutBatchWaitMilliseconds", 2, minimum=0) / 1000,
            work_limit=integer(fields, "rolloutBatchWorkLimit", 65_536), greedy=greedy,
        ) as actor:
            with (output / "events.jsonl").open("x", buffering=1) as journal:
                def record(event: JSONValue) -> None:
                    if isinstance(event, dict) and event.get("type") not in TRANSIENT_TRAINING_EVENT_TYPES:
                        row = {**event, "timestamp": datetime.now(UTC).isoformat(timespec="milliseconds")}
                        journal.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
                        emit(row)

                reports = await _evaluate_recipes(
                    output, version, actor, vocabulary, config, record, targets=targets, collector=collector,
                    concurrency=concurrency, greedy=greedy,
                )
    summary: JSONObject = {
        "checkpoint": str(metadata.directory), "round": version.completed_rounds, "policy_id": version.policy_id,
        "policy_seed": 0, "greedy": greedy, "seeds": list(seeds), "ascension": ascension, "reports": list(reports),
    }
    _write_json(output / "summary.json", summary)
