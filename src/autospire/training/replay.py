"""Record and profile fixed-trajectory RLOO updates."""

from pathlib import Path
from time import perf_counter
from typing import cast

import mlx.core as mx
from mlx import nn
from mlx.utils import tree_flatten

from autospire.config import (
    MOONLIGHT_MUON_KIND,
    ModelConfig,
    TrainingConfig,
    integer,
    normalize_seed,
    read_config,
    string,
)
from autospire.engine.session import EngineOptions
from autospire.identity import content_id, digest_bytes
from autospire.json_types import JSONObject, json_object, load_json
from autospire.mlx_model.recipe_runtime import recipe_policy
from autospire.mlx_model.recipe_steps import PreparedRecipeDecision
from autospire.recipes import DecisionRecipes
from autospire.training._support import (
    _MIB,
    Emit,
    _configure_memory,
    _critic_move_vocabulary,
    _optimizer,
    _read_recipe_checkpoint_metadata,
    _restore_scene_ema,
    _write_json,
)
from autospire.training.capture import _capture_checkpoint_recipes
from autospire.training.checkpoint import CheckpointMetadata, load_checkpoint_policy_tensors, load_checkpoint_tensors
from autospire.training.optimizing import (
    adam_comparison_configuration,
    make_optimizer,
    muon_parameter_names,
    optimizer_learning_rates,
)
from autospire.training.rloo import RLOOOptions, Rollout, train_rloo


def _recording_checkpoint_id(metadata: CheckpointMetadata) -> str:
    return content_id("rloo-recording-checkpoint", {
        "experiment_id": metadata.experiment_id, "completed_rounds": metadata.completed_rounds,
        "policy_id": metadata.policy_id, "optimizer_id": metadata.optimizer_id,
    })


async def record_rloo(
    checkpoint_path: Path, training_path: Path, output: Path, *, seed: str | None, emit: Emit,
    require_experiment_match: bool = False,
) -> None:
    from autospire.rollouts.critic_replay import write_critic_replay

    metadata = _read_recipe_checkpoint_metadata(checkpoint_path)
    configuration = TrainingConfig.from_json(read_config(training_path))
    fields = configuration.fields
    model_config = ModelConfig.from_json(metadata.model_configuration)
    if require_experiment_match and configuration.experiment_id(model_config) != metadata.experiment_id:
        raise ValueError(
            f"Default training configuration {training_path} does not match the checkpoint's experiment. "
            "Use --training to specify the training configuration."
        )
    critic = _critic_move_vocabulary(metadata, model_config)
    RLOOOptions.from_config(fields, critic_enabled=critic is not None)
    if configuration.optimizer_configuration() != metadata.optimizer_configuration:
        raise ValueError("Recording requires the checkpoint's optimizer configuration")
    checkpoint = load_checkpoint_policy_tensors(metadata)
    _configure_memory(configuration)
    training_seed = integer(fields, "trainingSeed", minimum=0)
    game_seed = normalize_seed(seed) if seed is not None else f"GRP-{training_seed:X}-{metadata.completed_rounds + 1}-1"
    group_size = integer(fields, "groupSize", minimum=2)
    lanes = min(group_size, integer(fields, "rolloutConcurrency"))
    output.mkdir(mode=0o700, parents=True)
    public = output / "public"
    capture = await _capture_checkpoint_recipes(
        checkpoint, EngineOptions.from_config(configuration.engine), public, [game_seed] * group_size, lanes,
        integer(configuration.engine, "decisionBudget"), recording=configuration,
    )
    episodes = [run for run in capture.episodes if run is not None and run.score() is not None]
    if len(episodes) < 2:
        raise ValueError(f"Recording needs two verified, scored runs from one opening. See {public / 'summary.json'}")
    recording: JSONObject = {
        "type": "rloo_recording", "checkpoint_id": _recording_checkpoint_id(metadata),
        "training_configuration": {**fields, "trainingSeed": str(training_seed)},
        "public_manifest_sha256": digest_bytes((public / "summary.json").read_bytes()),
        "run_ids": [run.run_id for run in episodes],
    }
    if critic is not None:
        move_id, move_count = critic
        recording["critic_sha256"] = write_critic_replay(
            output / "critic-inputs.json", episodes, move_vocabulary_id=move_id, move_count=move_count,
        )
    _write_json(output / "recording.json", recording)
    emit({
        "type": "rloo_recorded", "recording": str(output), "seed": game_seed, "policy_id": metadata.policy_id,
        "valid_runs": len(episodes), "planned_runs": group_size, "critic": critic is not None,
        "episode_steps": [len(run.steps) for run in episodes],
    })


def replay_rloo(
    checkpoint_path: Path, recording_path: Path, *, emit: Emit,
    optimizer_comparison: Path | None = None, device_memory: bool = False, debug_validation: bool = False,
) -> None:
    from autospire.rollouts.critic_replay import read_critic_replay
    from autospire.rollouts.recipe_replay import RecipeArchive

    metadata = _read_recipe_checkpoint_metadata(checkpoint_path)
    checkpoint = load_checkpoint_tensors(metadata)
    model_config = ModelConfig.from_json(metadata.model_configuration)
    critic = _critic_move_vocabulary(metadata, model_config)
    read_started = perf_counter()
    path = recording_path / "recording.json"
    recording = json_object(load_json(path.read_bytes()), str(path))
    if recording.get("type") != "rloo_recording" or recording.get("checkpoint_id") != _recording_checkpoint_id(metadata):
        raise ValueError("Replay requires the exact checkpoint used to record the group")
    fields = json_object(recording.get("training_configuration"), "recorded training configuration")
    configuration = TrainingConfig.from_json({**fields, "trainingSeed": int(string(fields, "trainingSeed"))})
    if configuration.optimizer_configuration() != metadata.optimizer_configuration:
        raise ValueError("Recorded configuration disagrees with the checkpoint optimizer")
    options = RLOOOptions.from_config(configuration.fields, critic_enabled=critic is not None).for_round(
        metadata.completed_rounds + 1,
    )
    _configure_memory(configuration)
    run_ids = recording.get("run_ids")
    if not isinstance(run_ids, list) or not all(isinstance(run_id, str) and run_id for run_id in run_ids):
        raise ValueError("Recording must specify its selected run IDs")
    manifest_digest = string(recording, "public_manifest_sha256")
    archive = RecipeArchive.open(recording_path / "public", manifest_digest)
    if metadata.vocabulary["recipeVocabularyID"] != archive.vocabulary.message.vocabulary_id:
        raise ValueError("Fixed profiling requires the checkpoint's recipe vocabulary")
    if archive.catalog_id != metadata.catalog_id:
        raise ValueError("Fixed profiling requires the checkpoint's native catalog")
    if archive.policy_id != metadata.policy_id:
        raise ValueError("Fixed profiling requires rollouts from the selected frozen policy")

    private = None
    if critic is not None:
        move_id, move_count = critic
        private = read_critic_replay(
            recording_path / "critic-inputs.json", string(recording, "critic_sha256"),
            move_vocabulary_id=move_id, move_count=move_count,
        )
    preparing = perf_counter()
    model = recipe_policy(archive.vocabulary.table_size, model_config, critic_move_count=critic[1] if critic else 0)
    preparation_seconds = perf_counter() - preparing

    def prepare_decision(decision: DecisionRecipes) -> PreparedRecipeDecision:
        nonlocal preparation_seconds
        started = perf_counter()
        prepared = model.prepare_decision(decision)
        preparation_seconds += perf_counter() - started
        return prepared

    runs = archive.read_group(cast(list[str], run_ids), critic=private, prepare_decision=prepare_decision)
    # Report archive reading separately from model setup and input preparation.
    read_seconds = perf_counter() - read_started - preparation_seconds
    preparing = perf_counter()
    rollouts = []
    for run in runs:
        score = run.score()
        if score is None:
            raise ValueError("Fixed profiling requires known remaining-progress scores")
        rollouts.append(Rollout(
            run.steps, score, run.behavior_logps, critic_inputs=run.critic_inputs, critic_credit=run.critic_credit,
        ))
    preparation_seconds += perf_counter() - preparing
    emit({
        "type": "rloo_profile_input", "policy_id": metadata.policy_id, "manifest_sha256": manifest_digest,
        "history_architecture": "mingru",
        "archive_read_seconds": read_seconds, "preparation_seconds": preparation_seconds,
        "episode_steps": [len(row.steps) for row in rollouts],
        "scene_row_lengths": [step.decision.entities.row_count for row in rollouts for step in row.steps],
        "history_row_lengths": [step.history_before.row_count for row in rollouts for step in row.steps],
    })
    memory_budget_mib = configuration.training_memory_budget_mib
    optimizer_configs: tuple[JSONObject, ...] = (metadata.optimizer_configuration,)
    phase = "synchronized_update" if device_memory else "update"
    if optimizer_comparison:
        phase = "optimizer"
        optimizer_config = TrainingConfig.from_json(read_config(optimizer_comparison)).optimizer_configuration()
        if optimizer_config["kind"] != MOONLIGHT_MUON_KIND:
            raise ValueError("Optimizer comparison requires optimizer: muon")
        adam_config = adam_comparison_configuration(optimizer_config)
        optimizer_configs = (adam_config, optimizer_config, optimizer_config, adam_config)

    muon_names = muon_parameter_names(model) if optimizer_comparison else frozenset()
    warmups = optimizer_configs[:2] if optimizer_comparison else optimizer_configs
    for iteration, optimizer_config in enumerate((*warmups, *optimizer_configs), start=-len(warmups)):
        model.load_weights(list(checkpoint.weights.items()), strict=True)
        if optimizer_comparison:
            _restore_scene_ema(model, checkpoint.optimizer_state)
            optimizer = make_optimizer(model, optimizer_config)
        else:
            optimizer = _optimizer(model, metadata, checkpoint.optimizer_state)
        mx.eval(model.parameters(), optimizer.state)
        mx.reset_peak_memory()
        started = perf_counter()
        metrics = train_rloo(
            model, optimizer, [rollouts], options=options, debug_validation=debug_validation,
            profile_device_memory=device_memory, training_memory_budget_bytes=memory_budget_mib * _MIB,
        )
        mx.eval(model.parameters(), optimizer.state)
        if iteration < 0:
            continue
        device_profile = metrics.device_profile
        report: JSONObject = {
            "type": "rloo_update_profile", "phase": phase, "optimizer": optimizer_config["kind"],
            "iteration": iteration, "debug_validation": debug_validation,
            "trainingMemoryBudgetMiB": memory_budget_mib,
            "wall_seconds": perf_counter() - started,
            "mlx_peak_active_bytes": max(mx.get_peak_memory(), device_profile.peak_active_bytes if device_profile else 0),
            "mlx_active_bytes": mx.get_active_memory(), "mlx_cache_bytes": mx.get_cache_memory(),
            "metrics": metrics.to_json(),
        }
        if device_profile is not None:
            report["device_profile"] = device_profile.to_json()
        if "learningRateSchedule" in optimizer_config and metrics.did_update:
            report.update(optimizer_learning_rates(optimizer))
        if optimizer_comparison:
            report["weight_update_rms"] = _weight_update_rms(model, checkpoint.weights, muon_names)
        emit(report)


def _weight_update_rms(
    model: nn.Module, original: dict[str, mx.array], muon_names: frozenset[str],
) -> JSONObject:
    partitions: dict[str, list[mx.array]] = {"routed_to_muon": [], "remaining": []}
    counts: dict[str, int] = dict.fromkeys(partitions, 0)
    for name, updated in tree_flatten(model.parameters()):
        key = "routed_to_muon" if name in muon_names else "remaining"
        delta = updated.astype(mx.float32) - original[name].astype(mx.float32)
        partitions[key].append(mx.sum(mx.square(delta)))
        counts[key] += delta.size
    return {key: mx.sqrt(mx.sum(mx.stack(terms)) / counts[key]).item() if terms else 0.0
            for key, terms in partitions.items()}
