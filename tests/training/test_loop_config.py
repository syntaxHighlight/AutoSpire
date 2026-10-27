"""Scene loop configuration is explicit, validated and checkpoint-compatible."""

from pathlib import Path

import pytest
import yaml

from training.config import parse_args, resolved_config


def test_example_yaml_cli_override_and_resolved_roundtrip(tmp_path: Path) -> None:
    example = Path(__file__).resolve().parents[2] / "configs/train/scene-trace-20m.yaml"
    args = parse_args(["--config", str(example), '--set', f'data.dataset={tmp_path}'])
    assert args.architecture == "scene-trace"
    example_model = yaml.safe_load(example.read_text())["model"]
    assert (args.scene_loops, args.trace_loops) == (
        example_model["scene"]["repeats"], example_model["trace"]["repeats"])
    assert (args.dimension, args.scene_layers, args.trace_layers) == (
        example_model["scene"]["width"], example_model["scene"]["layers"],
        example_model["trace"]["layers"])
    assert args.summary_tokens == example_model["scene"]["summary_tokens"]
    override = parse_args([
        "--config", str(example),
            '--set', f'data.dataset={tmp_path}',
            '--set', 'model.scene.repeats=3',
    ])
    assert override.scene_loops == 3
    resolved = resolved_config(override)
    assert resolved["model"]["scene"]["repeats"] == 3
    saved = tmp_path / "resolved.yaml"
    saved.write_text(yaml.safe_dump(resolved))
    assert resolved_config(parse_args(["--config", str(saved)])) == resolved


@pytest.mark.parametrize("field", ["scene_loops", "trace_loops"])
@pytest.mark.parametrize("value", ["0", "-1", "true", "1.5"])
def test_invalid_yaml_loop_count(tmp_path: Path, value: str, field: str) -> None:
    config = tmp_path / "invalid.yaml"
    config.write_text(f"trace:\n  architecture: scene-trace\nmodel:\n  {field}: {value}\n")
    with pytest.raises(SystemExit):
        parse_args(["--config", str(config), '--set', f'data.dataset={tmp_path}'])


@pytest.mark.parametrize("field", ["scene_loops", "trace_loops"])
@pytest.mark.parametrize("value", ["0", "-1", "true", "1.5"])
def test_invalid_cli_loop_count(tmp_path: Path, value: str, field: str) -> None:
    with pytest.raises(SystemExit):
        parse_args([
            '--set', f'data.dataset={tmp_path}',
            '--set', 'model.architecture=scene-trace',
            '--set', f'model.{field.split("_")[0]}.repeats={value}',
        ])


@pytest.mark.parametrize("field", ["scene_layers", "trace_layers"])
def test_layer_configuration_overrides_yaml(tmp_path: Path, field: str) -> None:
    config = tmp_path / "layers.yaml"
    config.write_text(yaml.safe_dump({"model": {field: 3}}))
    base = ['--set', f'data.dataset={tmp_path}', "--config", str(config)]
    assert getattr(parse_args(base), field) == 3
    path = f'model.{field.split("_")[0]}.layers'
    args = parse_args([*base, '--set', f'{path}=4'])
    assert resolved_config(args)["model"][field.split("_")[0]]["layers"] == 4
