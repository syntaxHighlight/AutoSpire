"""Canonical command-line overrides and operation-only argument boundaries."""

from pathlib import Path

import pytest

import training.config as config
from training.config import parse_args, resolved_config


def _sets(*assignments: str) -> list[str]:
    return [argument for assignment in assignments for argument in ("--set", assignment)]


def test_overrides_follow_yaml_and_resume_follows_overrides(tmp_path: Path) -> None:
    source = tmp_path / "train.yaml"
    source.write_text("training:\n  stages:\n    bc_epochs: 2\ncheckpoint:\n  resume: from-yaml\n")
    args = parse_args([
        "--config", str(source),
        *_sets(f"data.dataset={tmp_path}", "training.stages.bc_epochs=3", "training.stages.bc_epochs=4",
               "checkpoint.resume=from-set"),
        "--resume", "from-operation",
    ])
    assert args.bc_epochs == 4
    assert args.resume == "from-operation"
    assert args.dataset == tmp_path


@pytest.mark.parametrize(("assignment", "expected"), [
    ("training.accumulation.mode=tokens", {"mode": "tokens", "target": 1}),
    ("training.accumulation.target=7", {"mode": "microbatches", "target": 7}),
])
def test_single_accumulation_override_inherits_base_default(
    tmp_path: Path, assignment: str, expected: dict[str, object],
) -> None:
    args = parse_args(_sets(f"data.dataset={tmp_path}", assignment))
    assert resolved_config(args)["training"]["accumulation"] == expected


@pytest.mark.parametrize(("assignment", "expected"), [
    ("training.accumulation.mode=microbatches", {"mode": "microbatches", "target": 16}),
    ("training.accumulation.target=7", {"mode": "tokens", "target": 7}),
])
def test_single_accumulation_override_inherits_yaml(
    tmp_path: Path, assignment: str, expected: dict[str, object],
) -> None:
    source = tmp_path / "train.yaml"
    source.write_text("training:\n  accumulation:\n    mode: tokens\n    target: 16\n")
    args = parse_args(["--config", str(source), *_sets(f"data.dataset={tmp_path}", assignment)])
    assert resolved_config(args)["training"]["accumulation"] == expected


def test_typed_overrides_and_literal_string_values(tmp_path: Path) -> None:
    dataset = tmp_path / "dataset with spaces=one"
    args = parse_args(_sets(
        f"data.dataset={dataset}", "training.loader.jit=off",
        "runtime.recompute=false", "optimizer.adamw_lr=0.002",
        "model.scene.summary_queries=3", "runtime.device=gpu",
        "runtime.compile.mode=off", "evaluation.ascensions=[0, 1]",
        'logging.trackio_project="null"', 'data.catalog=""',
    ))
    assert args.dataset == dataset
    assert args.data_jit == "off"
    assert args.recompute is False
    assert args.lr == 0.002
    assert args.summary_queries == 3
    assert args.device == 'gpu'
    assert args.compile_mode == 'off'
    assert args.eval_ascensions == [0, 1]
    assert args.trackio_project == "null"
    assert args.catalog == ""


@pytest.mark.parametrize("assignment", [
    "training.stages.bc_epochs", "training.stages.bc_epochs=1.5", "training.stages.bc_epochs=true",
    "training.stages.bc_epochs=null", "training.stages.bc_epochs=auto", "training.stages.bc_epochs=0",
    "training.accumulation.target=0", "training.accumulation.mode=steps",
    "runtime.device=tpu", "runtime.compile.enabled=scene", "runtime.compile.enabled=[true]",
    "runtime.recompute=1", "evaluation.ascensions=[0, 0]", "evaluation.ascensions=[missing]",
    "model.scene.summary_queries=auto", "model.scene.summary_queries=1.5", "optimizer.adamw_lr=.inf",
    "model.dimension=128", "training.compile_query_head=true", "mps.fast_math=true",
    "trace.accumulation_tokens=8", "model.scene={width: 128}", "unknown.field=1",
])
def test_invalid_overrides_are_argument_errors(tmp_path: Path, assignment: str) -> None:
    with pytest.raises(SystemExit) as error:
        parse_args(_sets(f"data.dataset={tmp_path}", assignment))
    assert error.value.code == 2


def test_dataset_and_status_output_skip_daily_yaml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(config, "DEFAULT_CONFIG", tmp_path / "does-not-exist.yaml")
    args = parse_args(_sets(f"data.dataset={tmp_path}"))
    assert args.config is None
    assert (args.bc_epochs, args.mc_epochs, args.joint_epochs) == (4, 1, 4)
    assert args.device == "cpu"
    status = parse_args(["--status", *_sets(f"output.directory={tmp_path}")])
    assert status.config is None
    assert status.output == tmp_path


def test_other_overrides_still_load_daily_yaml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "daily.yaml"
    source.write_text(f"data:\n  dataset: {tmp_path}\ntraining:\n  stages:\n    bc_epochs: 3\n")
    monkeypatch.setattr(config, "DEFAULT_CONFIG", source)
    args = parse_args(_sets("runtime.device=cpu"))
    assert args.config == source
    assert args.bc_epochs == 3


@pytest.mark.parametrize("option", [
    ["--measure-warmup", "1"], ["--measure-steps", "3"],
    ["--measure-memory-interval-ms", "10"], ["--inspect-view", "combined"],
    ["--inspect-port", "8081"], ["--export-only"], ["--checkpoint", "checkpoint.pt"],
])
@pytest.mark.parametrize("mode", [[], ["--status"], ["--analyze"], ["--dashboard"]])
def test_operation_parameters_reject_unrelated_modes(
    tmp_path: Path, option: list[str], mode: list[str],
) -> None:
    with pytest.raises(SystemExit) as error:
        parse_args([*_sets(f"data.dataset={tmp_path}"), *mode, *option])
    assert error.value.code == 2


@pytest.mark.parametrize("mode", ["--analyze", "--measure", "--evaluate", "--evaluate-games", "--dashboard", "--inspect"])
def test_status_is_exclusive(tmp_path: Path, mode: str) -> None:
    with pytest.raises(SystemExit) as error:
        parse_args([*_sets(f"data.dataset={tmp_path}"), "--status", mode])
    assert error.value.code == 2


@pytest.mark.parametrize("mode", ["--status", "--analyze", "--measure", "--evaluate", "--evaluate-games",
                                  "--dashboard", "--inspect"])
def test_explicit_empty_resume_still_requires_training(tmp_path: Path, mode: str) -> None:
    with pytest.raises(SystemExit) as error:
        parse_args([*_sets(f"data.dataset={tmp_path}"), mode, "--resume="])
    assert error.value.code == 2
