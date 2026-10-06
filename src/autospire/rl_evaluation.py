"""Paired, character-balanced whole-game evaluation with explicit uncertainty."""

import random
import statistics
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

from autospire.rl_policy import ActorCritic
from autospire.rollout import (
    CHARACTERS,
    EngineFactory,
    EpisodeActionLimit,
    EpisodeResult,
    GameSession,
    write_json,
)


def evaluation_jobs(seed: int, per_character: int) -> list[tuple[str, str]]:
    return [(character, f"rl-eval-{seed}-{i}")
            for i in range(per_character) for character in CHARACTERS]


def evaluate(
    actor: ActorCritic, factory: EngineFactory, jobs: list[tuple[str, str]], *,
    num_envs: int, max_actions: int, per_floor: float, destination: Path,
    rest_site_guard: bool = False,
    crystal_controller: str = "disabled",
) -> list[EpisodeResult]:
    sessions = [GameSession(factory, max_actions=max_actions, per_floor=per_floor,
                            rest_site_guard=rest_site_guard,
                            crystal_controller=crystal_controller)
                for _ in range(min(num_envs, len(jobs)))]
    results: dict[tuple[str, str], EpisodeResult] = {}
    next_job = 0
    report: dict[str, Any] = {"action_selection": "greedy", "max_actions": max_actions,
                              "rest_site_guard": rest_site_guard,
                              "crystal_controller": crystal_controller,
                              "jobs": jobs, "episodes": [],
                              "errors": [], "complete": False}
    pool = ThreadPoolExecutor(max_workers=max(1, len(sessions)))
    try:
        while len(results) < len(jobs):
            starting = []
            active = []
            for session in sessions:
                if session.state is None or session.terminated:
                    if next_job >= len(jobs):
                        continue
                    starting.append(pool.submit(session.start, *jobs[next_job]))
                    next_job += 1
                active.append(session)
            for future in starting:
                future.result()
            prepared = [session.prepare() for session in active]
            choices = actor.sample_many([p[0] for p in prepared], [p[1] for p in prepared],
                                        greedy=True)
            stepping = [pool.submit(session.apply, pair[0], pair[1],
                                    choice[0], choice[1], choice[2])
                        for session, pair, choice in zip(active, prepared, choices, strict=True)]
            for step_future in stepping:
                try:
                    step_future.result()
                except EpisodeActionLimit:
                    # Automatic grid clicks can exhaust the budget inside apply().
                    # The session below records the partially completed game as truncated.
                    pass
            for session in active:
                if session.terminated:
                    result = session.result()
                    results[(result.character, result.seed)] = result
                elif len(session.actions) >= max_actions:
                    # A legal policy loop is a budget-limited outcome, not an engine failure.
                    act, floor = session.progress.position
                    result = EpisodeResult(
                        session.character, session.seed, False, session.progress.floors,
                        act, floor, len(session.actions), session.total_reward, truncated=True,
                        smith_cancellations=session.smith_cancellations,
                        smith_reentry_blocks=session.smith_reentry_blocks,
                        crystal_sessions=session.crystal_sessions,
                        crystal_actions=session.crystal_actions,
                        crystal_runs=session.crystal_runs,
                    )
                    results[(result.character, result.seed)] = result
                    session.close()
                    print(f"Evaluation action budget reached: {result.character} {result.seed}; "
                          f"truncated at {result.actions} actions (not a normal death).", flush=True)
                    session.state = None  # This lane may start the next evaluation job.
            report["episodes"] = [asdict(result) for result in results.values()]
            write_json(destination, report)
        report["complete"] = True
        report["episodes"] = [asdict(results[job]) for job in jobs]
        write_json(destination, report)
        return [results[job] for job in jobs]
    except BaseException as error:
        pool.shutdown(wait=True)
        report["errors"].append({"type": type(error).__name__, "message": str(error),
                                 "games": [s.diagnostic() for s in sessions]})
        write_json(destination, report)
        raise
    finally:
        pool.shutdown(wait=True)
        for session in sessions:
            session.close()


def compare(
    baseline: list[EpisodeResult], candidate: list[EpisodeResult], *, seed: int,
    minimum_games: int = 20, bootstrap_samples: int = 2000,
) -> dict[str, Any]:
    def keyed(rows: list[EpisodeResult]) -> dict[tuple[str, str], EpisodeResult]:
        result = {(row.character, row.seed): row for row in rows}
        if len(result) != len(rows):
            raise ValueError("duplicate evaluation game")
        return result
    left, right = keyed(baseline), keyed(candidate)
    if left.keys() != right.keys() or not left:
        raise ValueError("evaluation games are not paired")
    if {key[0] for key in left} != set(CHARACTERS):
        raise ValueError("evaluation must include all characters")
    rng = random.Random(seed)
    alpha = 0.05 / 12  # Two metrics, five characters and the macro average.

    def interval(values: list[float]) -> list[float]:
        ordered = sorted(values)
        return [ordered[int(alpha / 2 * (len(ordered) - 1))],
                ordered[int((1 - alpha / 2) * (len(ordered) - 1))]]

    characters: dict[str, Any] = {}
    distributions: dict[str, list[list[float]]] = {"win_rate": [], "floors": []}
    for character in CHARACTERS:
        keys = sorted(key for key in left if key[0] == character)
        entry: dict[str, Any] = {"games": len(keys)}
        for metric in distributions:
            before = [float(left[k].victory if metric == "win_rate" else left[k].floors)
                      for k in keys]
            after = [float(right[k].victory if metric == "win_rate" else right[k].floors)
                     for k in keys]
            deltas = [b - a for a, b in zip(before, after, strict=True)]
            samples = [statistics.mean(rng.choices(deltas, k=len(deltas)))
                       for _ in range(bootstrap_samples)]
            distributions[metric].append(samples)
            entry[metric] = {"baseline": statistics.mean(before),
                             "candidate": statistics.mean(after),
                             "delta": statistics.mean(deltas), "interval": interval(samples)}
        characters[character] = entry
    macro = {}
    for metric, character_samples in distributions.items():
        macro[metric] = {
            key: statistics.mean(characters[c][metric][key] for c in CHARACTERS)
            for key in ("baseline", "candidate", "delta")
        }
        macro[metric]["interval"] = interval(
            [statistics.mean(row) for row in zip(*character_samples, strict=True)])
    enough = all(row["games"] >= minimum_games for row in characters.values())
    regression = any(characters[c][m]["interval"][1] < 0
                     for c in CHARACTERS for m in distributions)
    improved = any(macro[m]["interval"][0] > 0 for m in distributions)
    truncated_games = {"baseline": sum(row.truncated for row in baseline),
                       "candidate": sum(row.truncated for row in candidate)}
    verdict = ("incomplete_episodes" if any(truncated_games.values()) else
               "insufficient_evidence" if not enough else "character_regression" if regression
               else "improved" if improved else "no_demonstrated_improvement")
    return {"characters": characters, "macro": macro, "verdict": verdict,
            "truncated_games": truncated_games,
            "method": "paired stratified bootstrap; Bonferroni 12 intervals",
            "bootstrap_samples": bootstrap_samples, "minimum_games": minimum_games,
            "note": "Progress improvement is not a claim of improved win rate. "
                    "No detected regression is not proof of equivalence. "
                    "Truncated games are non-wins within the action budget, not normal deaths; "
                    "their floor counts are partial progress."}
