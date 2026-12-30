"""Shared held-out evaluation for training and read-only checkpoint runs."""

import json
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING

from autospire.config import (
    ModelConfig,
    TrainingConfig,
    default_rollout_ascension,
    normalize_character_name,
    read_config,
    string,
    validate_character_experts,
)
from autospire.engine import EngineOptions, RunTarget
from autospire.engine.training_vocabulary import InstalledVocabulary, numeric_symbol_ids, vocabulary_symbols
from autospire.json_types import JSONObject, JSONValue, json_object, load_json, write_json
from autospire.recipes import RecipeVocabulary
from autospire.rollouts import recipe_collection
from autospire.rollouts.recipe_collection import RecipeEvaluation, recipe_vocabulary
from autospire.rollouts.trajectory import native_progress_score
from autospire.torch_model.recipe_runtime import RecipeActor, sampling_policy
from autospire.torch_model.sampling_policy import SamplingPolicy
from autospire.training import TRANSIENT_TRAINING_EVENT_TYPES
from autospire.training._support import Emit, FloorStats, PolicyVersion, _configure_memory
from autospire.training.checkpoint import (
    EMA_WEIGHTS_NAME,
    CheckpointMetadata,
    _sync_directory,
    evaluation_budget_exhausted,
    load_checkpoint_ema_weights,
    load_model_weights_with_vocab_migration,
    validate_evaluation_counts,
    verify_checkpoint_compatibility,
)
from autospire.training.checkpoint_store import (
    RestoredCheckpoint,
    latest_complete_checkpoint,
    require_distinct,
)

if TYPE_CHECKING:
    import torch


def load_sampling_policy(
    metadata: CheckpointMetadata,
    vocabulary: InstalledVocabulary,
    *,
    model_config: ModelConfig | None = None,
    characters: Sequence[str] | None = None,
    device: torch.device | None = None,
    use_ema: bool = True,
) -> SamplingPolicy:
    """Validate character experts, verify/remap vocabulary, and load sampling weights (EMA by default)."""
    resolved_model = model_config if model_config is not None else ModelConfig.from_json(metadata.model_configuration)
    if characters is not None:
        validate_character_experts(resolved_model, characters)
    verify_checkpoint_compatibility(
        metadata,
        vocabulary={
            "recipeVocabularyID": vocabulary.vocabulary_id,
            "tableSize": vocabulary.table_size,
            "criticMoveVocabularyID": metadata.vocabulary.get("criticMoveVocabularyID"),
            "criticMoveCount": metadata.vocabulary.get("criticMoveCount"),
        },
    )
    model = sampling_policy(
        vocabulary.table_size,
        resolved_model,
        device=device,
        numeric_symbol_ids=numeric_symbol_ids(vocabulary),
    )
    preloaded_weights = (
        load_checkpoint_ema_weights(metadata)
        if (
            use_ema
            and metadata.has_ema
            and (metadata.directory / EMA_WEIGHTS_NAME).is_file(follow_symlinks=False)
        )
        else None
    )
    weights, _, _ = load_model_weights_with_vocab_migration(
        metadata,
        model.state_dict(),
        vocabulary_id=vocabulary.vocabulary_id,
        table_size=vocabulary.table_size,
        new_symbols=lambda: vocabulary_symbols(vocabulary),
        weights=preloaded_weights,
        verify_tensors=False,
    )
    return model.load_weights(weights)


def fixed_targets(configuration: TrainingConfig) -> tuple[RunTarget, ...]:
    return tuple(
        RunTarget(name, configuration.rollout_ascensions[name]) for name in configuration.rollout_characters
    )


def evaluation_summary(
    version: PolicyVersion, targets: Sequence[RunTarget], reports: Sequence[JSONObject], *,
    greedy: bool, expected_attempts: int,
) -> JSONObject:
    """Count decision-budget exhaustion as a resolved defeat; only engine/timeout gaps omit mean_win_rate."""
    rates: list[float] = []
    for _, report in zip(targets, reports, strict=True):
        wins, verified, attempts = validate_evaluation_counts(report, expected_attempts=expected_attempts)
        budget = evaluation_budget_exhausted(report)
        if verified + budget == attempts:
            rates.append(wins / attempts)
    return {
        "type": "rloo_evaluation_summary", "round": version.completed_rounds, "policy_id": version.policy_id,
        "greedy": greedy, "rollout_ascensions": {target.character: target.ascension for target in targets},
        "mean_win_rate": sum(rates) / len(rates) if rates and len(rates) == len(targets) else None,
    }


async def evaluate_checkpoint(
    store: Path | RestoredCheckpoint, output: Path, *, characters: list[str] | None, ascension: int | None,
    seed_prefix: str, count: int, emit: Emit, greedy: bool = True, use_ema: bool = True,
) -> None:
    if isinstance(store, Path):
        store = RestoredCheckpoint(latest_complete_checkpoint(store), store)
    require_distinct(store.configuration_directory, output)
    metadata = store.metadata
    model_config = ModelConfig.from_json(metadata.model_configuration)
    fields = read_config(store.training_path)
    # Keep both game and action sampling seeds fixed across policies.
    fields.pop("curriculum", None)  # Standalone evaluation always uses the fixed comparison panel.
    fields["trainingSeed"] = 0
    fields["evaluation"] = {"everyRounds": 1, "seeds": {"prefix": seed_prefix, "count": count}}
    if characters is not None:
        fields["rolloutCharacters"] = list(characters)
        if fields.get("rolloutAscensions") is not None:
            configured = json_object(fields["rolloutAscensions"], "rolloutAscensions")
            fields["rolloutAscensions"] = {
                name: configured.get(name, default_rollout_ascension(name)) for name in characters
            }
    config = TrainingConfig.from_json(fields)
    validate_character_experts(model_config, config.rollout_characters)
    assert config.evaluation is not None
    seeds = config.evaluation.seeds
    targets = (
        fixed_targets(config) if ascension is None
        else tuple(RunTarget(name, ascension) for name in config.rollout_characters)
    )
    concurrency = min(config.rollout.concurrency, len(seeds) * len(targets))
    version = PolicyVersion(
        metadata.completed_rounds, metadata.optimizer_updates,
        metadata.online_policy_id or f"round-{metadata.completed_rounds}",
    )
    output.mkdir(parents=True)
    _configure_memory()
    engine = EngineOptions.from_config(config.engine)
    async with recipe_collection.RecipeCollector(
        engine, concurrency=concurrency,
    ) as collector:
        vocabulary = recipe_vocabulary(await collector.load_catalog())
        verify_checkpoint_compatibility(metadata, vocabulary={
            "recipeVocabularyID": vocabulary.message.vocabulary_id, "tableSize": vocabulary.table_size,
            "criticMoveVocabularyID": metadata.vocabulary.get("criticMoveVocabularyID"),
            "criticMoveCount": metadata.vocabulary.get("criticMoveCount"),
        })

        def load_policy() -> SamplingPolicy:
            return load_sampling_policy(
                metadata,
                vocabulary.message,
                model_config=model_config,
                characters=config.rollout_characters,
                use_ema=use_ema,
            )

        async with RecipeActor(
            load_policy, width=min(config.rollout.target_batch_width, concurrency), concurrency=concurrency,
            wait_seconds=config.rollout.wait_seconds,
            work_limit=config.rollout.work_limit, greedy=greedy,
        ) as actor:
            with (output / "events.jsonl").open("x", buffering=1) as journal:
                def record(event: JSONValue) -> None:
                    if isinstance(event, dict) and event.get("type") not in TRANSIENT_TRAINING_EVENT_TYPES:
                        row = {**event, "timestamp": datetime.now(UTC).isoformat(timespec="milliseconds")}
                        journal.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
                        emit(row)

                reports = await evaluate_recipes(
                    output, version, actor, vocabulary, config, record, targets=targets, collector=collector,
                    concurrency=concurrency, greedy=greedy,
                )
                panel_summary = evaluation_summary(version, targets, reports, greedy=greedy, expected_attempts=len(seeds))
                record(panel_summary)
    used_ema = (
        use_ema
        and metadata.has_ema
        and (metadata.directory / EMA_WEIGHTS_NAME).is_file(follow_symlinks=False)
    )
    summary: JSONObject = {
        "mean_win_rate": panel_summary["mean_win_rate"], "rollout_ascensions": panel_summary["rollout_ascensions"],
        "checkpoint": str(metadata.directory), "round": version.completed_rounds, "policy_id": version.policy_id,
        "policy_seed": 0, "greedy": greedy, "used_ema": used_ema,
        "seeds": list(seeds), "ascension": ascension, "reports": list(reports),
    }
    write_json(output / "summary.json", summary)


def _new_directory(parent: Path, name: str) -> Path:
    candidate = parent / name
    serial = 2
    while candidate.exists():
        candidate = parent / f"{name}-capture-{serial}"
        serial += 1
    return candidate


def _evaluation_panel_target(completed: int, target: RunTarget) -> tuple[str, JSONObject]:
    assert target.ascension is not None
    name = f"round-{completed}-{target.character}-a{target.ascension}"
    target_fields: JSONObject = {
        "character": target.character, "target_ascension": target.ascension,
    }
    return name, target_fields


def _find_completed_evaluation(
    parent: Path, version: PolicyVersion, name: str, target_fields: JSONObject, settings_id: str,
    receipts: Sequence[JSONValue], *, expected_attempts: int,
) -> JSONObject | None:
    expected_character = normalize_character_name(string(target_fields, "character"))
    expected_ascension = target_fields["target_ascension"]

    def matches(saved: JSONObject) -> bool:
        saved_character = saved.get("character")
        saved_ascension = saved.get("target_ascension")
        if (
            saved.get("policy_id") != version.policy_id
            or saved.get("settings_id") != settings_id
            or not isinstance(saved_character, str)
            or normalize_character_name(saved_character) != expected_character
            or type(saved_ascension) is not int
            or saved_ascension != expected_ascension
        ):
            return False
        if saved.get("round") != version.completed_rounds:
            raise ValueError(f"Evaluation report disagrees with the policy: {name}")
        if saved.get("status") != "completed":
            return False
        _, verified, _ = validate_evaluation_counts(saved, expected_attempts=expected_attempts)
        if verified and saved.get("ascension") != expected_ascension:
            raise ValueError(f"Evaluation report disagrees with target ascension: {name}")
        return True

    for candidate in receipts:
        if isinstance(candidate, dict) and matches(candidate):
            return candidate
    for path in (
        *sorted(parent.glob(f"{name}/metrics.json")),
        *sorted(parent.glob(f"{name}-capture-*/metrics.json")),
    ):
        saved = json_object(load_json(path.read_bytes()), str(path))
        if matches(saved):
            return saved
    return None


def _verify_evaluation_seeds(evaluation: RecipeEvaluation, seeds: Sequence[str]) -> None:
    manifest_seeds = evaluation.manifest.get("seeds")
    if manifest_seeds is not None and manifest_seeds != list(seeds):
        raise ValueError("Evaluation used different seeds from the configured held-out seeds")
    lanes = evaluation.manifest.get("lanes")
    if not isinstance(lanes, list) or not lanes:
        raise ValueError("Evaluation used different seeds from the configured held-out seeds")
    observed: list[str] = []
    for lane in lanes:
        episodes = json_object(lane, "evaluation lane").get("episodes")
        if not isinstance(episodes, list) or not episodes:
            raise ValueError("Evaluation used different seeds from the configured held-out seeds")
        for row in episodes:
            observed.append(string(json_object(row, "evaluation episode"), "seed"))
    if Counter(observed) != Counter(seeds) or len(evaluation.runs) != len(seeds):
        raise ValueError("Evaluation used different seeds from the configured held-out seeds")


async def evaluate_recipes(
    experiment: Path, version: PolicyVersion, actor: RecipeActor, vocabulary: RecipeVocabulary,
    configuration: TrainingConfig, emit: Emit, *, targets: Sequence[RunTarget] | None = None,
    collector: recipe_collection.RecipeCollector, concurrency: int | None = None, greedy: bool | None = None,
    receipts: JSONObject | None = None, debug_validation: bool = False,
) -> list[JSONObject]:
    settings = configuration.evaluation
    assert settings is not None
    use_greedy = settings.greedy if greedy is None else greedy
    seeds = list(settings.seeds)
    decision_budget = configuration.engine.decision_budget
    policy_seed = configuration.training_seed
    settings_id = sha256(json.dumps([seeds, use_greedy, policy_seed, decision_budget]).encode()).hexdigest()
    # The caller retains completed panels if a sibling fails or training is interrupted.
    if receipts is None:
        receipts = {}
    prior_receipts = dict(receipts)
    receipts.clear()
    completed = version.completed_rounds
    attempts = len(seeds)
    parent = experiment / "evaluation"
    if targets is None:
        targets = fixed_targets(configuration)
    if not parent.exists():
        parent.mkdir()
        _sync_directory(experiment)

    reports: dict[int, JSONObject] = {}
    pending: list[tuple[int, RunTarget, str, JSONObject]] = []
    for index, resolved in enumerate(targets):
        name, target_fields = _evaluation_panel_target(completed, resolved)
        candidate_receipts: list[JSONValue] = []
        if name in prior_receipts:
            candidate_receipts.append(prior_receipts[name])
        candidate_receipts.extend(value for key, value in prior_receipts.items() if key != name)
        saved = _find_completed_evaluation(
            parent, version, name, target_fields, settings_id, candidate_receipts,
            expected_attempts=attempts,
        )
        if saved is not None:
            # The panel label does not change the policy, difficulty, or seed set.
            saved = dict(saved)
            if configuration.curriculum is not None:
                saved["panel"] = "curriculum"
            else:
                saved.pop("panel", None)
            receipts[name] = saved
            emit({**saved, "type": "rloo_evaluation_restored"})
            reports[index] = saved
        else:
            pending.append((index, resolved, name, target_fields))
    if not pending:
        return [reports[index] for index in range(len(targets))]

    rollout_concurrency = configuration.rollout_concurrency
    eval_concurrency = min(rollout_concurrency if concurrency is None else concurrency, collector.concurrency)

    panels: list[tuple[Path, RunTarget]] = []
    contexts: list[JSONObject] = []
    for _, target, name, target_fields in pending:
        panels.append((_new_directory(parent, name), target))
        context: JSONObject = {"round": completed, "attempts": attempts, **target_fields}
        if configuration.curriculum is not None:
            context["panel"] = "curriculum"
        contexts.append(context)
        emit({"type": "rloo_evaluation_started", **context})

    def report_progress(panel: int, count: int) -> None:
        emit({"type": "rloo_evaluation_progress", "completed_runs": count, **contexts[panel]})

    def finish_panel(panel: int, evaluation: RecipeEvaluation) -> None:
        index, _, name, _ = pending[panel]
        directory, _ = panels[panel]
        context = contexts[panel]
        _verify_evaluation_seeds(evaluation, seeds)
        report = _evaluation_report(
            evaluation, version, directory, {**context, "settings_id": settings_id}, use_greedy,
            expected_attempts=attempts,
        )
        write_json(directory / "metrics.json", report, durable=True)
        _sync_directory(parent)
        receipts[name] = report
        reports[index] = report
        emit(report)

    previous_width, previous_greedy = actor.batch_width, actor.greedy
    try:
        actor.set_width(min(configuration.rollout.target_batch_width, eval_concurrency))
        actor.set_greedy(use_greedy)
        await collector.collect_recipes(
            panels, seeds, vocabulary=vocabulary, decision_budget=decision_budget, policy_id=version.policy_id,
            choose=actor, policy_seed=policy_seed, rollout_concurrency=eval_concurrency,
            debug_validation=debug_validation,
            on_run_finished=report_progress, on_panel_finished=finish_panel,
        )
    finally:
        actor.set_greedy(previous_greedy)
        actor.set_width(previous_width)
    return [reports[index] for index in range(len(targets))]


def _evaluation_report(
    evaluation: RecipeEvaluation, version: PolicyVersion, directory: Path, context: JSONObject, greedy: bool,
    *, expected_attempts: int,
) -> JSONObject:
    completed_runs = [run for run in evaluation.runs if run is not None]
    lanes = evaluation.manifest.get("lanes")
    budget_exhausted = 0
    if isinstance(lanes, list):
        for lane in lanes:
            if not isinstance(lane, dict):
                continue
            episodes = lane.get("episodes")
            if isinstance(episodes, list):
                budget_exhausted += sum(
                    1 for ep in episodes if isinstance(ep, dict) and ep.get("stop") == "budget"
                )
    floors = FloorStats()
    scores: list[float] = []
    wins = act1_boss_wins = act2_boss_wins = 0
    for run in completed_runs:
        if run.ascension != context["target_ascension"]:
            raise ValueError(f"Evaluation run {run.run_id} disagrees with target ascension")
        wins += run.outcome.victory_score
        if run.progress is not None:
            act1_boss_wins += int(run.progress.bosses_by_act[0] > 0)
            act2_boss_wins += int(len(run.progress.bosses_by_act) > 1 and run.progress.bosses_by_act[1] > 0)
            floors.add(sum(run.progress.floors_by_act))
            scores.append(native_progress_score(run.progress, run.ascension))
    report: JSONObject = {
        "type": "rloo_evaluation", "policy_id": version.policy_id,
        "status": "completed", "directory": str(directory),
        "greedy": greedy,
        "wins": wins, "act1_boss_wins": act1_boss_wins, "act2_boss_wins": act2_boss_wins,
        "verified_terminal_runs": len(completed_runs),
        "budget_exhausted": budget_exhausted,
        "known_scores": len(scores),
        "mean_remaining_progress": sum(scores) / len(scores) if scores else None,
        **floors.to_json(),
        **context,
    }
    if "character" in context:
        report["ascension"] = completed_runs[0].ascension if completed_runs else None
    validate_evaluation_counts(report, expected_attempts=expected_attempts)
    return report
