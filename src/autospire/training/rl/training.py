"""Orchestrate sampling, complete PPO updates and independent evaluation."""

import json
import random
import signal
import time
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from typing import Any

import torch

from autospire.game.engine import EngineClient
from autospire.monitoring.metrics import LocalMonitor
from autospire.monitoring.progress import TrainingProgress
from autospire.monitoring.terminal import TrainingUI
from autospire.training.rl.assessment import PairedAssessment
from autospire.training.rl.config import TrainConfig
from autospire.training.rl.diagnostics import fixed_diagnostics
from autospire.training.rl.metrics import dashboard_metrics, episode_metrics
from autospire.training.rl.persistence import TrainingRun, file_hash
from autospire.training.rl.ppo import update
from autospire.training.rl.rollout import EngineFactory, ParallelCollector


class TrainingSession:
    """Own live engines and phase transitions; TrainingRun owns durable state."""

    def __init__(self, run: TrainingRun, factory: EngineFactory, ui: TrainingUI | None,
                 *, resume: bool) -> None:
        self.run, self.config, self.factory, self.ui = run, run.config, factory, ui
        config = run.config
        self.resume = resume
        self.collector = ParallelCollector(factory, num_envs=config.num_envs, seed=config.seed,
                                           per_floor=config.reward_per_floor,
                                           max_actions=config.max_episode_actions,
                                           rest_site_guard=config.rest_site_guard,
                                           crystal_controller=config.crystal_controller,
                                           reuse_engine=config.reuse_engine,
                                           automatic_policy_version=config.automatic_policy_version)
        self.collector.next_episode = run.next_episode
        self.progress = TrainingProgress(run.output, ui)
        self.monitor: LocalMonitor | None = None
        self.stopping = False
        self.interrupt_count = 0
        self.phase = "initializing"

    def interrupt(self, signum: int, frame: Any) -> None:
        self.interrupt_count += 1
        self.stopping = True
        if self.phase != "updating" or self.interrupt_count > 1:
            raise KeyboardInterrupt
        print("Stop requested; finishing this complete PPO update before saving.", flush=True)

    def _checkpoint_progress(self) -> None:
        run = self.run
        self.progress.record(force=True, checkpoint=str(run.checkpoint_path),
                             checkpoint_round=run.completed)
        self.progress.summary({"检查点": f"第 {run.completed} 轮 · {run.checkpoint_path.name}"})

    def _initialize(self) -> PairedAssessment:
        config, run = self.config, self.run
        self.progress.stage("初始化", round=run.completed, target_rounds=config.rounds,
                            checkpoint=str(run.checkpoint_path), checkpoint_round=run.completed)
        self._checkpoint_progress()
        if config.trackio:
            self.monitor = LocalMonitor(run.output, {**asdict(config), "logging": {
                "diagnostics": True, "dashboard": config.dashboard, "project": "autospire-rl",
            }}, resume=self.resume)
        if config.compile:
            print(f"PPO torch.compile: {config.compile_backend}; first calls include compilation. "
                  "Use --no-compile to disable.", flush=True)
            run.actor.policy.compile_backbones(config.compile_backend)
        assessment = PairedAssessment(run, self.factory, self.progress, self.monitor)
        if config.eval_every:
            self.phase = "baseline evaluation"
            assessment.prepare_baseline()
            if run.evaluation_pending():
                self.phase = "candidate evaluation"
                assessment.evaluate_current()
        return assessment

    def _training_round(self, round_number: int) -> dict[str, Any]:
        config, run, progress = self.config, self.run, self.progress
        self.phase = "sampling"
        progress.stage("采样完整游戏动作", total=config.rollout_size, round=round_number)
        progress.summary({"训练轮次": f"{round_number}/{config.rounds}"})
        run.reserve_sampling(self.collector.next_episode, round_number)
        started = time.monotonic()
        batch = self.collector.collect(run.actor, config.rollout_size,
                                       progress_callback=progress.sampling)
        sampling_seconds = time.monotonic() - started
        probe_path = run.output / "diagnostic-samples.json"
        probe_metrics: dict[str, float] = {}
        if batch and config.diagnostics and config.probe_every and not probe_path.exists():
            probe_metrics = fixed_diagnostics(run.actor, batch, path=probe_path,
                                              samples=config.probe_samples, seed=config.seed,
                                              anchor_round=run.completed)
        self.phase = "updating"
        progress.stage("PPO 策略更新", round=round_number)
        started = time.monotonic()
        metrics = (update(run.actor, run.optimizer, batch, config.ppo) if batch else
                   {"updates": 0.0, "planned_updates": 0.0,
                    "update_completion_percent": 0.0, "automatic_only": 1.0})
        update_seconds = time.monotonic() - started
        if batch and config.diagnostics and config.probe_every and (
                round_number % config.probe_every == 0 or round_number == config.rounds):
            anchor_seconds = probe_metrics.get("seconds", 0.0)
            probe_metrics = fixed_diagnostics(run.actor, batch, path=probe_path,
                                              samples=config.probe_samples, seed=config.seed,
                                              anchor_round=round_number)
            probe_metrics["seconds"] += anchor_seconds
        entry = self._round_metrics(metrics, probe_metrics, round_number, len(batch),
                                    sampling_seconds, update_seconds)
        # A first interrupt defers until both optimization and durable commit finish.
        run.commit(entry, self.collector.next_episode)
        self._checkpoint_progress()
        self.phase = "logging"
        self._report_round(entry)
        return entry

    def _round_metrics(self, metrics: dict[str, float], probes: dict[str, float], round_number: int,
                       batch_size: int, sampling_seconds: float,
                       update_seconds: float) -> dict[str, Any]:
        run, collector = self.run, self.collector
        complete_actions = collector.collected_actions
        entry = {**metrics, "round": round_number, "actions": run.actions + complete_actions,
                 "complete_actions": complete_actions, "policy_transitions": batch_size,
                 "automatic_actions": collector.collected_automatic_actions,
                 "controller_actions": collector.collected_controller_actions,
                 "crystal_actions": collector.collected_controller_actions,
                 "external_actions": (complete_actions - collector.collected_automatic_actions
                                      - collector.collected_controller_actions),
                 "action_tokens": collector.collected_action_tokens,
                 "rollout_overshoot": collector.overshoot,
                 "automatic_policy_version": self.config.automatic_policy_version,
                 "discount_time": "external_decisions",
                 "updates": run.updates + int(metrics["updates"]),
                 "minibatch_updates": int(metrics["updates"]),
                 "episodes": run.episodes + len(collector.episodes),
                 "sampling_seconds": sampling_seconds, "update_seconds": update_seconds,
                 **collector.timings, "completed_games": [asdict(row) for row in collector.episodes]}
        if self.config.crystal_controller != "disabled":
            entry["crystal_games"] = sum(row.crystal_sessions > 0 for row in collector.episodes)
        entry["sampling_actions_per_second"] = complete_actions / max(sampling_seconds, 1e-9)
        entry.update({key.removeprefix("rl/"): value for key, value in
                      episode_metrics(collector.episodes, "rl/training_games").items()})
        entry.update({f"probe/{key}": value for key, value in probes.items()})
        return entry

    def _report_round(self, entry: dict[str, Any]) -> None:
        run, games, progress = self.run, self.collector.episodes, self.progress
        visible = dashboard_metrics({f"rl/{key}": value for key, value in entry.items()})
        progress.record(force=True, round=run.completed, actions=run.actions,
                        training_games=len(games), metrics=visible)
        progress.summary({
            "采样完成局": str(len(games)),
            "采样平均楼层": f"{mean(row.floors for row in games):.2f}" if games else "暂无结果",
            "采样胜率": f"{mean(float(row.victory) for row in games):.1%}" if games else "暂无结果",
            "吞吐": f"{entry['sampling_actions_per_second']:.1f} 动作/秒",
            "PPO KL / 更新完成": f"{entry['approximate_kl']:.4f} / "
                                 f"{entry['update_completion_percent']:.0f}%",
        })
        if self.ui is None:
            print(json.dumps({"round": run.completed, "actions": run.actions, **visible}), flush=True)
        if self.monitor:
            self.monitor.log(visible, step=run.completed)

    def execute(self) -> dict[str, Any]:
        previous_handler = signal.signal(signal.SIGINT, self.interrupt)
        try:
            assessment = self._initialize()
            for round_number in range(self.run.completed + 1, self.config.rounds + 1):
                self._training_round(round_number)
                if self.stopping:
                    break
                if self.run.evaluation_pending():
                    self.phase = "candidate evaluation"
                    assessment.evaluate_current()
            self.phase = "exporting"
            self.progress.stage("保存最终模型", round=self.run.completed)
            result = self.run.finish(stopped=self.stopping)
            self.progress.finish(str(result["status"]), round=self.run.completed,
                                 actions=self.run.actions)
            self.progress.log(f"训练结束：已完成 {self.run.completed} 轮、"
                              f"{self.run.actions} 个完整游戏动作。")
            return result
        except BaseException as error:
            self.collector.pool.shutdown(wait=True)
            durable_round = self.run.fail(error, self.phase, self.collector)
            self.progress.finish("interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                                 error=str(error), round=durable_round)
            self.progress.log(f"{self.phase} 阶段停止：{error}；"
                              f"可恢复到第 {durable_round} 轮完整检查点。")
            raise
        finally:
            signal.signal(signal.SIGINT, previous_handler)
            self.collector.close()
            if self.monitor:
                self.monitor.close()


def run_training(config: TrainConfig, *, resume: bool = False,
                 factory: EngineFactory | None = None,
                 ui: TrainingUI | None = None) -> dict[str, Any]:
    config.validate()
    torch.set_num_threads(config.threads)
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    if factory is None:
        dll = Path(config.engine) / "src/Sts2Headless/bin/Debug/net9.0/Sts2Headless.dll"
        engine_hash = file_hash(dll)

        def factory() -> EngineClient:
            return EngineClient(Path(config.engine), timeout=config.engine_timeout,
                                allow_run_reuse=config.reuse_engine)
    else:
        engine_hash = "injected-test-transport"
    run = TrainingRun(config, resume=resume, engine_hash=engine_hash)
    return TrainingSession(run, factory, ui, resume=resume).execute()
