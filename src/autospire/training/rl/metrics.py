"""Project full round and paired evaluation measurements onto the dashboard."""

from statistics import mean
from typing import Any

from autospire.training.rl.rollout import EpisodeResult


def episode_metrics(episodes: list[EpisodeResult], prefix: str) -> dict[str, float]:
    """Only completed games contribute; an empty rollout does not imply zero wins."""
    result = {f"{prefix}/completed_games": float(len(episodes))}
    if not episodes:
        return result
    groups = {"all": episodes}
    for episode in episodes:
        groups.setdefault(episode.character, []).append(episode)
    for name, rows in groups.items():
        result.update({
            f"{prefix}/{name}/win_rate": mean(float(row.victory) for row in rows),
            f"{prefix}/{name}/floors": mean(row.floors for row in rows),
            f"{prefix}/{name}/reward": mean(row.reward for row in rows),
            f"{prefix}/{name}/actions": mean(row.actions for row in rows),
            f"{prefix}/{name}/games": float(len(rows)),
            f"{prefix}/{name}/truncated_games": float(sum(row.truncated for row in rows)),
        })
    return result


def comparison_metrics(comparison: dict[str, Any]) -> dict[str, float]:
    """Expose the exact paired report, including role-balanced macro results."""
    result = {}
    for group, metrics in {"macro": comparison["macro"], **comparison["characters"]}.items():
        prefix = f"rl/evaluation/{group}"
        if "games" in metrics:
            result[f"{prefix}/games"] = float(metrics["games"])
        for metric in ("win_rate", "floors"):
            for value in ("baseline", "candidate", "delta"):
                result[f"{prefix}/{metric}/{value}"] = float(metrics[metric][value])
            low, high = metrics[metric]["interval"]
            result[f"{prefix}/{metric}/interval_low"] = float(low)
            result[f"{prefix}/{metric}/interval_high"] = float(high)
    result["rl/evaluation/improved"] = float(comparison["verdict"] == "improved")
    for name, count in comparison["truncated_games"].items():
        result[f"rl/evaluation/truncated_games/{name}"] = float(count)
    return result


def dashboard_metrics(values: dict[str, Any]) -> dict[str, float]:
    """A bounded dashboard; full measurements remain in the experiment's JSON files."""
    names = {
        "rl/evaluation/macro/floors/baseline": "overview/floors_initial",
        "rl/evaluation/macro/floors/candidate": "overview/floors_current",
        "rl/evaluation/macro/win_rate/baseline": "overview/win_rate_initial",
        "rl/evaluation/macro/win_rate/candidate": "overview/win_rate_current",
        "rl/approximate_kl": "overview/approximate_kl",
        "rl/explained_variance": "overview/explained_variance",
        "rl/sampling_actions_per_second": "overview/actions_per_second",
        "rl/update_completion_percent": "diagnostics/update_completion_percent",
        "rl/stopping_kl_ratio": "diagnostics/stopping_kl_ratio",
        "rl/value_error_relative": "diagnostics/value_error_relative",
        "rl/crystal_games": "overview/crystal_games",
        "rl/policy_loss": "learning/policy_loss",
        "rl/value_loss": "learning/value_loss",
        "rl/conditional_entropy": "learning/conditional_entropy",
        "rl/value_error_rmse": "learning/value_error_rmse",
        "rl/gradient_norm": "diagnostics/gradient_norm",
        "rl/sampling_seconds": "runtime/sampling_seconds",
        "rl/update_seconds": "runtime/update_seconds",
        "rl/actions": "runtime/complete_actions",
        "rl/episodes": "runtime/completed_games",
    }
    result = {target: float(values[source]) for source, target in names.items() if source in values}
    for source, value in values.items():
        # Separate training outcomes from paired, role-balanced independent evaluation.
        for prefix, target in (("rl/training_games/", "sampling/"),
                               ("rl/evaluation/", "evaluation/"),
                               ("rl/baseline/", "initial_policy/")):
            if source.startswith(prefix):
                result[target + source.removeprefix(prefix)] = float(value)
    return result
