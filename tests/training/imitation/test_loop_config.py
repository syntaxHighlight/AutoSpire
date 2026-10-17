"""Scene loop configuration is explicit, validated and checkpoint-compatible."""

from pathlib import Path

import pytest
import torch
import yaml

from autospire.training.imitation.checkpoints import load_resume, training_signature
from autospire.training.imitation.config import parse_args, resolved_config


def test_example_yaml_cli_override_and_resolved_roundtrip(tmp_path: Path) -> None:
    example = Path(__file__).resolve().parents[3] / "configs/train/scene-trace-loop.yaml"
    args = parse_args(["--config", str(example), "--dataset", str(tmp_path)])
    assert args.architecture == "scene-trace"
    assert args.scene_loops == args.trace_loops == 2
    assert (args.dimension, args.scene_layers, args.trace_layers) == (32, 1, 1)
    assert args.summary_tokens == 2
    override = parse_args([
        "--config", str(example), "--dataset", str(tmp_path), "--scene-loops", "3",
    ])
    assert override.scene_loops == 3
    resolved = resolved_config(override)
    assert resolved["model"]["scene_loops"] == 3
    saved = tmp_path / "resolved.yaml"
    saved.write_text(yaml.safe_dump(resolved))
    assert resolved_config(parse_args(["--config", str(saved)])) == resolved


@pytest.mark.parametrize("field", ["scene_loops", "trace_loops"])
@pytest.mark.parametrize("value", ["0", "-1", "true", "1.5"])
def test_invalid_yaml_loop_count(tmp_path: Path, value: str, field: str) -> None:
    config = tmp_path / "invalid.yaml"
    config.write_text(f"trace:\n  architecture: scene-trace\nmodel:\n  {field}: {value}\n")
    with pytest.raises(SystemExit):
        parse_args(["--config", str(config), "--dataset", str(tmp_path)])


@pytest.mark.parametrize("field", ["scene_loops", "trace_loops"])
@pytest.mark.parametrize("value", ["0", "-1", "true", "1.5"])
def test_invalid_cli_loop_count(tmp_path: Path, value: str, field: str) -> None:
    with pytest.raises(SystemExit):
        parse_args([
            "--dataset", str(tmp_path), "--architecture", "scene-trace", "--" + field.replace("_", "-"), value,
        ])


@pytest.mark.parametrize("field", ["scene-loops", "trace-loops"])
def test_legacy_rejects_looping(tmp_path: Path, field: str) -> None:
    assert parse_args(["--dataset", str(tmp_path)]).scene_loops == 1
    with pytest.raises(SystemExit):
        parse_args(["--dataset", str(tmp_path), "--" + field, "2"])


@pytest.mark.parametrize("field", ["scene_loops", "trace_loops", "scene_layers", "trace_layers"])
def test_checkpoint_missing_model_field_is_rejected(tmp_path: Path, field: str) -> None:
    path = tmp_path / "old.pt"
    args = parse_args(["--dataset", str(tmp_path), "--resume", str(path)])
    signature = training_signature(args)
    signature["model"].pop(field)
    torch.save({"version": 1, "signature": signature, "epoch": 0}, path)
    with pytest.raises(ValueError, match="Incompatible resume configuration"):
        load_resume(args)


@pytest.mark.parametrize("canonical,old", [
    ("scene_layers", "encoder_layers"), ("trace_layers", "decoder_layers"),
])
def test_layer_configuration_uses_only_new_names(tmp_path: Path, canonical: str, old: str) -> None:
    config = tmp_path / "layers.yaml"
    base = ["--dataset", str(tmp_path), "--architecture", "scene-trace"]
    new_flag, old_flag = "--" + canonical.replace("_", "-"), "--" + old.replace("_", "-")
    config.write_text(f"model:\n  {canonical}: 3\n")
    args = parse_args([*base, "--config", str(config)])
    assert getattr(args, canonical) == 3
    assert not hasattr(args, old)
    resolved = resolved_config(args)["model"]
    assert resolved[canonical] == 3 and old not in resolved
    assert getattr(parse_args([*base, "--config", str(config), new_flag, "4"]), canonical) == 4
    assert getattr(parse_args([*base, new_flag, "3", new_flag, "4"]), canonical) == 4
    legacy = resolved_config(parse_args(["--dataset", str(tmp_path), new_flag, "3"]))
    assert legacy["model"][canonical] == 3 and old not in legacy["model"]
    for model in ({old: 3}, {canonical: 3, old: 3}):
        config.write_text(yaml.safe_dump({"model": model}))
        with pytest.raises(SystemExit):
            parse_args([*base, "--config", str(config)])
    with pytest.raises(SystemExit):
        parse_args([*base, old_flag, "3"])
