"""Shared held-out evaluation for training and read-only checkpoint runs."""

import asyncio
import json
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

from autospire.config import ModelConfig, TrainingConfig, read_config, string
from autospire.engine import EngineOptions, RunTarget
from autospire.engine.training_vocabulary import numeric_symbol_ids, vocabulary_symbols
from autospire.json_types import JSONObject, JSONValue, json_object, load_json, write_json
from autospire.recipes import RecipeVocabulary
from autospire.rollouts import recipe_collection
from autospire.rollouts.recipe_collection import RecipeEvaluation, recipe_vocabulary
from autospire.rollouts.trajectory import native_score
from autospire.torch_model.recipe_policy import RecipePolicy
from autospire.torch_model.recipe_runtime import RecipeActor, recipe_policy
from autospire.training import TRANSIENT_TRAINING_EVENT_TYPES
from autospire.training._support import Emit, FloorStats, PolicyVersion, _configure_memory
from autospire.training.checkpoint import (
    _WEIGHTS,
    _load_arrays,
    _sync_directory,
    remap_checkpoint_vocabulary,
    verify_checkpoint_compatibility,
)
from autospire.training.checkpoint_store import (
    RestoredCheckpoint,
    latest_complete_checkpoint,
    require_distinct,
)


async def evaluate_checkpoint(
    store: Path | RestoredCheckpoint, output: Path, *, characters: list[str] | None, ascension: int,
    seed_prefix: str, count: int, emit: Emit, greedy: bool = False,
) -> None:
    if isinstance(store, Path):
        store = RestoredCheckpoint(latest_complete_checkpoint(store), store)
    require_distinct(store.configuration_directory, output)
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
    seeds = config.evaluation.seeds
    targets = [RunTarget(name, ascension) for name in config.rollout_characters]
    concurrency = min(config.rollout.concurrency, len(seeds) * len(targets))
    version = PolicyVersion(
        metadata.completed_rounds, metadata.optimizer_updates,
        metadata.online_policy_id or f"round-{metadata.completed_rounds}",
    )
    output.mkdir(parents=True)
    _configure_memory()
    engine = EngineOptions.from_config(config.engine)
    scene_override = (
        model_config.scene_visibility.to_vocab_override()
        if model_config.scene_visibility is not None
        else None
    )
    vocab_overrides = {"scene_policy": scene_override} if scene_override is not None else None
    async with recipe_collection.RecipeCollector(
        engine, concurrency=concurrency, critic_inputs=True, vocab_overrides=vocab_overrides,
    ) as collector:
        vocabulary = recipe_vocabulary(await collector.load_catalog())
        move_id, move_count = await collector.bind_critic_vocabulary(vocabulary)
        verify_checkpoint_compatibility(metadata, vocabulary={
            "recipeVocabularyID": vocabulary.message.vocabulary_id, "tableSize": vocabulary.table_size,
            "criticMoveVocabularyID": move_id, "criticMoveCount": move_count,
        })

        def load_policy() -> RecipePolicy:
            model = recipe_policy(
                vocabulary.table_size, model_config, critic_move_count=move_count,
                numeric_symbol_ids=numeric_symbol_ids(vocabulary.message),
            )
            weights = _load_arrays(metadata.directory / _WEIGHTS)
            if (
                metadata.vocabulary.get("recipeVocabularyID") != vocabulary.message.vocabulary_id
                or metadata.vocabulary.get("tableSize") != vocabulary.table_size
                or metadata.vocabulary.get("criticMoveVocabularyID") != move_id
                or metadata.vocabulary.get("criticMoveCount") != move_count
            ):
                weights, _, _ = remap_checkpoint_vocabulary(
                    weights,
                    None,
                    old_vocabulary=metadata.vocabulary,
                    new_symbols=vocabulary_symbols(vocabulary.message),
                    new_moves=vocabulary.message.moves,
                    new_move_id=move_id,
                    expected_weights=model.state_dict(),
                )
            return model.load_weights(weights)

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
    summary: JSONObject = {
        "checkpoint": str(metadata.directory), "round": version.completed_rounds, "policy_id": version.policy_id,
        "policy_seed": 0, "greedy": greedy, "seeds": list(seeds), "ascension": ascension, "reports": list(reports),
    }
    write_json(output / "summary.json", summary)


def _new_directory(parent: Path, name: str) -> Path:
    candidate = parent / name
    serial = 2
    while candidate.exists():
        candidate = parent / f"{name}-capture-{serial}"
        serial += 1
    return candidate


def _evaluation_panel_target(completed: int, target: RunTarget | None) -> tuple[str, JSONObject]:
    name = f"round-{completed}" if target is None else f"round-{completed}-{target.character}"
    target_fields: JSONObject = {} if target is None else {
        "character": target.character, "target_ascension": target.ascension,
    }
    return name, target_fields


def _find_completed_evaluation(
    parent: Path, version: PolicyVersion, name: str, target_fields: JSONObject, settings_id: str,
    receipt: JSONValue,
) -> JSONObject | None:
    def matches(saved: JSONObject) -> bool:
        if (saved.get("policy_id") != version.policy_id
                or saved.get("settings_id") != settings_id
                or saved.get("character") != target_fields.get("character")
                or any(saved.get(key) != value for key, value in target_fields.items())):
            return False
        if saved.get("round") != version.completed_rounds:
            raise ValueError(f"Evaluation report disagrees with the policy: {name}")
        return saved.get("status") == "completed"

    if isinstance(receipt, dict) and matches(receipt):
        return receipt
    for path in (*parent.glob(f"{name}/metrics.json"), *parent.glob(f"{name}-capture-*/metrics.json")):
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
    configuration: TrainingConfig, emit: Emit, *, targets: Sequence[RunTarget | None] = (None,),
    collector: recipe_collection.RecipeCollector, concurrency: int | None = None, greedy: bool | None = None,
    receipts: JSONObject | None = None,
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
    completed = version.completed_rounds
    parent = experiment / "evaluation"
    durable = configuration.curriculum is not None
    if not parent.exists():
        parent.mkdir()
        if durable:
            _sync_directory(experiment)

    reports: dict[int, JSONObject] = {}
    pending: list[tuple[int, RunTarget | None, str, JSONObject]] = []
    for index, target in enumerate(targets):
        name, target_fields = _evaluation_panel_target(completed, target)
        saved = _find_completed_evaluation(parent, version, name, target_fields, settings_id, receipts.pop(name, None))
        if saved is not None:
            receipts[name] = saved
            emit({**saved, "type": "rloo_evaluation_restored"})
            reports[index] = saved
        else:
            pending.append((index, target, name, target_fields))
    if not pending:
        return [reports[index] for index in range(len(targets))]

    rollout_concurrency = configuration.rollout_concurrency
    eval_concurrency = min(rollout_concurrency if concurrency is None else concurrency, collector.concurrency)
    panel_concurrency = max(1, eval_concurrency // len(pending))
    attempts = len(seeds)
    remaining = len(pending) * attempts
    producers = min(eval_concurrency, remaining)

    async def run_panel(target: RunTarget | None, name: str, target_fields: JSONObject) -> JSONObject:
        directory = _new_directory(parent, name)
        context: JSONObject = {"round": completed, "attempts": attempts, **target_fields}
        emit({"type": "rloo_evaluation_started", **context})

        def report_progress(count: int) -> None:
            nonlocal remaining, producers
            emit({"type": "rloo_evaluation_progress", "completed_runs": count, **context})
            remaining -= 1
            if remaining < producers:
                producers = remaining
                actor.set_producers(producers)

        evaluation = await collector.collect_recipes(
            directory, seeds, vocabulary=vocabulary, decision_budget=decision_budget,
            policy_id=version.policy_id, choose=actor,
            policy_seed=policy_seed, on_run_finished=report_progress, target=target,
            rollout_concurrency=panel_concurrency, manage_producers=False, critic_inputs=False,
        )
        _verify_evaluation_seeds(evaluation, seeds)
        report = _evaluation_report(evaluation, version, directory, {**context, "settings_id": settings_id}, use_greedy)
        write_json(directory / "metrics.json", report, durable=durable)
        if durable:
            _sync_directory(parent)
        receipts[name] = report
        emit(report)
        return report

    previous_width, previous_producers, previous_greedy = actor.batch_width, actor.producers, actor.greedy
    try:
        actor.set_width(min(configuration.rollout.target_batch_width, eval_concurrency))
        actor.set_producers(producers)
        actor.set_greedy(use_greedy)
        async with asyncio.TaskGroup() as tasks:
            running = {
                index: tasks.create_task(run_panel(target, name, target_fields))
                for index, target, name, target_fields in pending
            }
        reports.update((index, task.result()) for index, task in running.items())
    finally:
        actor.set_greedy(previous_greedy)
        actor.set_width(previous_width)
        actor.set_producers(previous_producers)
    return [reports[index] for index in range(len(targets))]


def _evaluation_report(
    evaluation: RecipeEvaluation, version: PolicyVersion, directory: Path, context: JSONObject, greedy: bool,
) -> JSONObject:
    completed_runs = [run for run in evaluation.runs if run is not None]
    floors = FloorStats()
    scores: list[float] = []
    wins = act1_boss_wins = act2_boss_wins = 0
    for run in completed_runs:
        wins += run.outcome.victory_score
        if run.progress is not None:
            act1_boss_wins += int(run.progress.bosses_by_act[0] > 0)
            act2_boss_wins += int(len(run.progress.bosses_by_act) > 1 and run.progress.bosses_by_act[1] > 0)
            floors.add(sum(run.progress.floors_by_act))
        if (score := native_score(run.progress, run.ascension)) is not None:
            scores.append(score)
    report: JSONObject = {
        "type": "rloo_evaluation", "policy_id": version.policy_id,
        "status": "completed", "directory": str(directory),
        "greedy": greedy,
        "wins": wins, "act1_boss_wins": act1_boss_wins, "act2_boss_wins": act2_boss_wins,
        "verified_terminal_runs": len(completed_runs), "known_scores": len(scores),
        "mean_remaining_progress": sum(scores) / len(scores) if scores else None,
        **floors.to_json(),
        **context,
    }
    if "character" in context:
        report["ascension"] = completed_runs[0].ascension if completed_runs else None
    return report
