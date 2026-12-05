"""End-to-end RLOO measurements from the normal online training loop."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from rich import box
from rich.console import Console
from rich.table import Table

from autospire.config import ModelConfig, TrainingConfig, integer, read_config, real
from autospire.json_types import JSONObject, JSONValue, json_object
from autospire.training.console import TrainingConsole


@dataclass(frozen=True, slots=True)
class _Timing:
    planned_runs: int
    valid_runs: int
    committed_policy_decisions: int
    capture_seconds: float
    update_seconds: float
    checkpoint_wall_seconds: float
    round_wall_seconds: float
    commit_interval_seconds: float
    capture_update_overlap_seconds: float
    round_peak_mlx_active_bytes: int

    @property
    def decisions_per_second(self) -> float:
        return self.committed_policy_decisions / self.commit_interval_seconds

    @classmethod
    def from_event(cls, event: JSONObject) -> _Timing:
        summary = json_object(event["summary"], "Round summary")
        return cls(
            planned_runs=integer(summary, "planned_runs"),
            valid_runs=integer(summary, "valid_runs", minimum=0),
            committed_policy_decisions=integer(event, "committed_policy_decisions", minimum=0),
            capture_seconds=real(summary, "capture_seconds"),
            update_seconds=real(summary, "update_seconds"),
            checkpoint_wall_seconds=real(event, "checkpoint_wall_seconds"),
            round_wall_seconds=real(event, "round_wall_seconds"),
            commit_interval_seconds=real(event, "commit_interval_seconds"),
            capture_update_overlap_seconds=real(event, "capture_update_overlap_seconds"),
            round_peak_mlx_active_bytes=integer(event, "round_peak_mlx_active_bytes", minimum=0),
        )

    def to_json(self) -> JSONObject:
        return {**asdict(self), "committed_policy_decisions_per_second": self.decisions_per_second}

    def add_row(self, table: Table, label: str) -> None:
        table.add_row(
            label, f"{self.valid_runs}/{self.planned_runs}", str(self.committed_policy_decisions),
            f"{self.decisions_per_second:.2f}", f"{self.capture_seconds:.2f}", f"{self.update_seconds:.2f}",
            f"{self.checkpoint_wall_seconds:.2f}", f"{self.commit_interval_seconds:.2f}",
            f"{self.round_peak_mlx_active_bytes / 2**30:.2f}",
        )


async def profile_rloo_online(
    model_path: Path, training_path: Path, experiment: Path, *,
    warmup_rounds: int, measure_rounds: int, rollout_concurrency: int | None, device_memory: bool,
) -> None:
    from autospire.training.online import train_configured_online

    if warmup_rounds < 0 or measure_rounds < 1:
        raise ValueError("--warmup-rounds must be nonnegative and --measure-rounds must be positive")
    model = ModelConfig.from_json(read_config(model_path))
    fields: JSONObject = {
        **read_config(training_path),
        "rounds": warmup_rounds + measure_rounds, "evaluation": None,
        "adaptiveRollout": None, "profileDeviceMemory": device_memory,
    }
    fields.pop("curriculum", None)
    if rollout_concurrency is not None:
        fields["rolloutConcurrency"] = rollout_concurrency
    configuration = TrainingConfig.from_json(fields)
    experiment.mkdir(parents=True)

    commits: list[JSONObject] = []
    with TrainingConsole() as progress:
        def receive(event: JSONValue) -> None:
            progress.handle(event)
            if isinstance(event, dict) and event.get("type") == "rloo_round_committed":
                commits.append(event)

        await train_configured_online(model, configuration, experiment, emit=receive)

    measured = commits[warmup_rounds:]
    timings = [_Timing.from_event(event) for event in measured]
    measured_elapsed = sum(row.commit_interval_seconds for row in timings)
    total = _Timing(
        planned_runs=sum(row.planned_runs for row in timings),
        valid_runs=sum(row.valid_runs for row in timings),
        committed_policy_decisions=sum(row.committed_policy_decisions for row in timings),
        capture_seconds=sum(row.capture_seconds for row in timings),
        update_seconds=sum(row.update_seconds for row in timings),
        checkpoint_wall_seconds=sum(row.checkpoint_wall_seconds for row in timings),
        round_wall_seconds=measured_elapsed,
        commit_interval_seconds=measured_elapsed,
        capture_update_overlap_seconds=sum(row.capture_update_overlap_seconds for row in timings),
        round_peak_mlx_active_bytes=max(row.round_peak_mlx_active_bytes for row in timings),
    )
    report: JSONObject = {
        "warmup_rounds": warmup_rounds,
        "model_configuration": model.to_json(),
        "training_configuration": fields,
        "measured_rounds": [
            {"round": event["round"], "policy_lag": event["policy_lag"],
             "optimizer_updates": event["optimizer_updates"], "behavior_optimizer_updates": event["behavior_optimizer_updates"],
             **timing.to_json()}
            for event, timing in zip(measured, timings, strict=True)
        ],
        "total": total.to_json(),
    }
    phase_seconds: dict[str, float] = {}
    if device_memory:
        for event in measured:
            phases = json_object(event["device_phase_seconds"], "Device phase times")
            for phase in phases:
                phase_seconds[phase] = phase_seconds.get(phase, 0) + real(phases, phase)
        report["device_phase_seconds"] = {**phase_seconds}
    output = experiment / "profile.json"
    output.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")

    console = Console()
    concurrency = integer(fields, "rolloutConcurrency")
    simultaneous = min(concurrency, integer(fields, "groupsPerRound") * integer(fields, "groupSize"))
    console.print(f"RLOO online profile · {warmup_rounds} warmup · {measure_rounds} measured")
    console.print(f"{concurrency} engine lanes (up to {simultaneous} simultaneous runs)")
    if device_memory:
        console.print("Synchronized device profiling enabled")
    table = Table(
        box=box.SIMPLE_HEAVY, collapse_padding=True, pad_edge=False,
        caption="Decisions that contribute to policy loss",
    )
    for name in ("Round", "Runs", "Decisions", "Dec/s", "Rollout s", "Update s", "Save s", "Wall s", "Peak GiB"):
        table.add_column(name, justify="right", no_wrap=True)
    for event, timing in zip(measured, timings, strict=True):
        timing.add_row(table, str(event["round"]))
    total.add_row(table, "Total")
    console.print(table)
    if phase_seconds:
        phases = Table("Device phase", "Total s")
        for phase in sorted(phase_seconds, key=phase_seconds.__getitem__, reverse=True):
            phases.add_row(phase, f"{phase_seconds[phase]:.3f}")
        console.print(phases)
    console.print(f"Report {output}", markup=False, highlight=False, soft_wrap=True)
