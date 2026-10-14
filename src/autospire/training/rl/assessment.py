"""Paired independent evaluation against the frozen initial policy."""

import json
from statistics import mean
from typing import Any

from autospire.monitoring.metrics import LocalMonitor
from autospire.monitoring.progress import TrainingProgress
from autospire.policy.artifacts import load_policy
from autospire.training.rl.actor import ActorCritic
from autospire.training.rl.evaluation import compare, evaluate, evaluation_jobs
from autospire.training.rl.metrics import comparison_metrics, dashboard_metrics, episode_metrics
from autospire.training.rl.persistence import TrainingRun
from autospire.training.rl.randomness import restore_rng, rng_state
from autospire.training.rl.rollout import EngineFactory, EpisodeResult, write_json


class PairedAssessment:
    def __init__(self, run: TrainingRun, factory: EngineFactory, progress: TrainingProgress,
                 monitor: LocalMonitor | None) -> None:
        self.run, self.factory, self.progress, self.monitor = run, factory, progress, monitor
        config = run.config
        self.jobs = evaluation_jobs(config.seed, config.eval_games_per_character)
        self.baseline: list[EpisodeResult] = []

    def _evaluate(self, actor: ActorCritic, filename: str) -> list[EpisodeResult]:
        config = self.run.config
        return evaluate(actor, self.factory, self.jobs, num_envs=config.num_envs,
                        rest_site_guard=config.rest_site_guard,
                        crystal_controller=config.crystal_controller,
                        reuse_engine=config.reuse_engine,
                        automatic_policy_version=config.automatic_policy_version,
                        max_actions=config.max_episode_actions, per_floor=config.reward_per_floor,
                        destination=self.run.output / filename,
                        progress_callback=self.progress.evaluation)

    def prepare_baseline(self) -> None:
        config, progress = self.run.config, self.progress
        progress.stage("独立评估初始策略", total=len(self.jobs))
        path = self.run.output / "baseline.json"
        saved = json.loads(path.read_text()) if path.exists() else {}
        if saved.get("complete"):
            self.baseline = [EpisodeResult(**row) for row in saved["episodes"]]
        else:
            preserved = rng_state(config.device)
            try:
                initial = ActorCritic(load_policy(self.run.initial_path)).to(config.device)
                initial.requires_grad_(False)
                if config.compile:
                    initial.policy.compile_backbones(config.compile_backend)
                self.baseline = self._evaluate(initial, "baseline.json")
            finally:
                restore_rng(preserved, config.device)
        summary = episode_metrics(self.baseline, "rl/baseline")
        progress.summary({"初始策略楼层": f"{summary['rl/baseline/all/floors']:.2f}",
                          "初始策略胜率": f"{summary['rl/baseline/all/win_rate']:.1%}"})
        if self.monitor:
            self.monitor.log({
                **dashboard_metrics(summary),
                **{f"overview/{metric}_initial": mean(
                    summary[f"rl/baseline/{role}/{metric}"]
                    for role in {episode.character for episode in self.baseline})
                   for metric in ("floors", "win_rate")},
            }, step=self.run.completed)

    def evaluate_current(self) -> None:
        run, config, progress = self.run, self.run.config, self.progress
        progress.stage("独立评估当前策略", total=len(self.jobs), round=run.completed)
        candidate = self._evaluate(run.actor, f"evaluation-{run.completed:06d}.json")
        comparison = compare(self.baseline, candidate, seed=config.seed,
                             minimum_games=config.eval_minimum_games,
                             bootstrap_samples=config.bootstrap_samples)
        write_json(run.output / f"comparison-{run.completed:06d}.json", comparison)
        self._report(comparison, len(candidate))

    def _report(self, comparison: dict[str, Any], candidate_games: int) -> None:
        floors, wins = comparison["macro"]["floors"], comparison["macro"]["win_rate"]
        truncated, progress = comparison["truncated_games"], self.progress
        progress.summary({
            "独立评估楼层": f"{floors['baseline']:.2f} → {floors['candidate']:.2f}"
                            f"（差值 {floors['delta']:+.2f}）",
            "独立评估胜率": f"{wins['baseline']:.1%} → {wins['candidate']:.1%}",
            "评估局数 / 截断": f"{candidate_games} / {truncated['candidate']}",
        })
        progress.record(force=True, evaluation_round=self.run.completed,
                        evaluation={"floors": floors, "win_rate": wins,
                                    "truncated_games": truncated, "verdict": comparison["verdict"]})
        for role, metrics in comparison["characters"].items():
            progress.log(f"评估 {role} · 楼层 {metrics['floors']['candidate']:.2f}"
                         f" · 胜率 {metrics['win_rate']['candidate']:.1%} · {metrics['games']}局")
        if self.monitor:
            self.monitor.log(dashboard_metrics(comparison_metrics(comparison)),
                             step=self.run.completed)
