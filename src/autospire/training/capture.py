"""Collect recipe trajectories from a frozen policy checkpoint."""

from collections.abc import Sequence
from pathlib import Path

import mlx.core as mx

from autospire.config import ModelConfig, TrainingConfig, integer
from autospire.engine.session import EngineOptions
from autospire.json_types import JSONObject
from autospire.mlx_model.inputs import EntityVocabulary
from autospire.mlx_model.recipe_runtime import RecipeActor, recipe_policy
from autospire.recipes import RecipeVocabulary
from autospire.rollouts.recipe_collection import RecipeEvaluation
from autospire.training._support import _critic_move_vocabulary, _read_recipe_checkpoint_metadata
from autospire.training.checkpoint import LoadedCheckpointPolicy, load_checkpoint_policy_tensors


async def collect_checkpoint_recipes(
    checkpoint_path: Path, options: EngineOptions, output: Path, seeds: Sequence[str], lanes: int, budget: int,
    *, debug_validation: bool = False,
) -> JSONObject:
    checkpoint = load_checkpoint_policy_tensors(_read_recipe_checkpoint_metadata(checkpoint_path))
    capture = await _capture_checkpoint_recipes(
        checkpoint, options, output, seeds, lanes, budget,
        debug_validation=debug_validation,
    )
    return capture.manifest


async def _capture_checkpoint_recipes(
    checkpoint: LoadedCheckpointPolicy, options: EngineOptions, output: Path, seeds: Sequence[str], lanes: int, budget: int,
    *, recording: TrainingConfig | None = None, debug_validation: bool = False,
) -> RecipeEvaluation:
    from autospire.rollouts.recipe_collection import RecipeCollector

    metadata = checkpoint.metadata
    model_config = ModelConfig.from_json(metadata.model_configuration)
    critic = _critic_move_vocabulary(metadata, model_config)
    collect_critic = recording is not None and critic is not None
    fields = recording.fields if recording is not None else {}
    async with RecipeCollector(options, concurrency=lanes, critic_inputs=collect_critic) as collector:
        catalog = await collector.load_catalog()
        vocabulary = RecipeVocabulary.from_entities(
            EntityVocabulary.from_catalog(catalog.record, catalog.id), catalog.canonical_card_parameters,
        )
        if metadata.catalog_id != catalog.id or metadata.vocabulary["recipeVocabularyID"] != vocabulary.message.vocabulary_id:
            raise ValueError("Checkpoint and collected recipe vocabulary disagree")
        if collect_critic and await collector.bind_critic_vocabulary(vocabulary) != critic:
            raise ValueError("Checkpoint and recorded critic move vocabulary disagree")
        model = recipe_policy(vocabulary.table_size, model_config, critic_move_count=critic[1] if critic else 0)
        model.load_weights(list(checkpoint.weights.items()), strict=True)
        mx.eval(model.parameters())
        async with RecipeActor(
            model, width=min(lanes, integer(fields, "rolloutBatchSize", lanes), integer(fields, "onlineMaximumInFlight", lanes)),
            wait_seconds=integer(fields, "rolloutBatchWaitMilliseconds", 2, minimum=0) / 1000,
            work_limit=integer(fields, "rolloutBatchWorkLimit", 65_536),
        ) as actor:
            return await collector.collect_recipes(
                output, seeds, vocabulary=vocabulary, decision_budget=budget, policy_id=metadata.policy_id,
                choose=actor, finish=actor.finish, policy_seed=integer(fields, "trainingSeed", 0, minimum=0),
                native_archive=True, debug_validation=debug_validation,
            )
