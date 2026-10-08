"""Validation, fixed probes and update telemetry for one imitation run."""

import math
import time

import torch

from autospire.encoding.tensors import collate
from autospire.monitoring.metrics import DecisionMetrics, fixed_records, probe, sample_labels
from autospire.training.data.preflight import decode_record
from autospire.training.data.streams import sample_batches


class TrainingDiagnostics:
    def __init__(self, args, model, optimizers, inputs, ui, writer, monitor):
        self.args, self.model, self.optimizers = args, model, optimizers
        self.inputs, self.ui, self.writer, self.monitor = inputs, ui, writer, monitor
        self.probes = {}
        self.reset_window()

    def reset_window(self):
        self.window_started = time.perf_counter()
        self.clipped = self.window_batches = self.window_samples = 0

    @torch.no_grad()
    def evaluate(self):
        self.model.eval()
        metrics = DecisionMetrics()
        for chunk in self.ui.track(
            sample_batches(self.inputs.samples("validation"), self.args.batch_size), "验证",
            math.ceil(self.inputs.counts["validation"] / self.args.batch_size),
        ):
            observations, spaces, actions = zip(*chunk)
            batch = collate(observations, self.model.vocabulary).to(self.args.device)
            metrics.add(self.model, self.model.encode(batch), spaces, actions,
                        [sample_labels(obs) for obs in observations])
        return metrics.result()

    def initial_validation(self):
        values = self.evaluate()
        self.ui.log(f"初始验证损失：{values['token_ce']:.4f}")
        self.ui.summary({
            "验证损失": f"{values['token_ce']:.4f}",
            "完整游戏动作准确率": f"{values['exact_action_accuracy']:.1%}",
        })
        if self.writer:
            for key, value in values.items():
                self.writer.add_scalar("validation/" + key, value, 0)
            self.writer.flush()
        if self.monitor:
            self.monitor.log({"validation/" + key: value for key, value in values.items()}, 0)
        return values

    def prepare_probes(self, step):
        if self.monitor and self.args.probe_every:
            self.ui.stage("准备固定监控样本")
            for name in (("train", "validation") if self.args.diagnostics else ("validation",)):
                selected = fixed_records(
                    self.inputs.records(name), self.args.probe_samples, self.args.split_seed,
                )
                self.probes[name] = [decode_record(*record) for record in selected]
            self.log_probes(step)
        self.reset_window()

    def log_probes(self, step):
        for name, selected in self.probes.items():
            values, cases = probe(self.model, selected, diagnostics=self.args.diagnostics)
            if self.args.diagnostics:
                self.monitor.log({**{f"probe/{name}/{k}": v for k, v in values.items()},
                                  f"cases/{name}": self.monitor.table(cases)}, step)
            else:
                key = (f"representation/layer_{len(self.model.encoder.layer)}"
                       "/max_abs_difference/below_1e-5_fraction")
                if key in values:
                    self.monitor.log({"health/entity_collapse_fraction": values[key]}, step)
        self.reset_window()

    def needs_details(self, step, count):
        return bool(self.monitor and self.args.diagnostics
                    and ((step + 1) % self.args.log_every == 0 or count == 0))

    def log_update(self, loss, grad_norm, module_grads, sample_count, progress, first_batch):
        log_step = progress.step % self.args.log_every == 0 or first_batch
        rates = {"learning_rate/" + type(opt).__name__: opt.param_groups[0]["lr"]
                 for opt in self.optimizers}
        if self.monitor:
            self.clipped += grad_norm > 1
            self.window_batches += 1
            self.window_samples += sample_count
            if log_step:
                elapsed = time.perf_counter() - self.window_started
                values = {
                    "train/step_token_ce": loss, "train/gradient_norm": grad_norm,
                    "train/clipped_fraction": self.clipped / self.window_batches,
                    "train/samples_per_second": self.window_samples / max(elapsed, 1e-9),
                    "epoch": progress.epoch + 1, **module_grads, **rates,
                }
                if self.args.device == "mps":
                    values["system/mps_allocated_mb"] = torch.mps.current_allocated_memory() / 2**20
                    values["system/mps_driver_mb"] = torch.mps.driver_allocated_memory() / 2**20
                self.monitor.log(values, progress.step)
                self.reset_window()
        if log_step:
            self.ui.log(f"step {progress.step} · loss {loss:.4f}")
            self.ui.summary({"更新步数": progress.step, "训练损失": f"{loss:.4f}"})
            if self.writer:
                for key, value in {"train/step_token_ce": loss,
                                   "train/gradient_norm": grad_norm, **rates}.items():
                    self.writer.add_scalar(key, value, progress.step)

    def epoch_completed(self, progress, seconds, sample_count):
        epoch = progress.epoch + 1
        metrics = {"epoch": epoch, "train_token_ce": progress.total / progress.count,
                   "train_seconds": seconds, "validation": self.evaluate()}
        if self.writer:
            self.writer.add_scalar("loss/train", metrics["train_token_ce"], epoch)
            self.writer.add_scalar("loss/validation", metrics["validation"]["token_ce"], epoch)
            self.writer.add_scalar("timing/train_seconds", seconds, epoch)
            for key, value in metrics["validation"].items():
                self.writer.add_scalar("validation/" + key, value, epoch)
            self.writer.flush()
        if self.monitor:
            self.monitor.log({"epoch": epoch, "loss/train": metrics["train_token_ce"],
                              "timing/train_seconds": seconds,
                              **{"validation/" + k: v for k, v in metrics["validation"].items()}},
                             progress.step)
        self.reset_window()
        self.ui.log(
            f"第 {epoch} 轮完成 · train {metrics['train_token_ce']:.4f}"
            f" · val {metrics['validation']['token_ce']:.4f}"
            f" · accuracy {metrics['validation']['exact_action_accuracy']:.1%}"
        )
        self.ui.summary({
            "训练轮数": f"{epoch}/{self.args.epochs}",
            "训练损失": f"{metrics['train_token_ce']:.4f}",
            "验证损失": f"{metrics['validation']['token_ce']:.4f}",
            "完整游戏动作准确率": f"{metrics['validation']['exact_action_accuracy']:.1%}",
            "样本/秒": f"{sample_count / max(seconds, 1e-9):.1f}",
        })
        progress.report["epochs"].append(metrics)
