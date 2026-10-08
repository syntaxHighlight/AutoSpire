"""Locate and load local policy artifacts without training orchestration."""

from pathlib import Path
from typing import Any, cast

import torch

from autospire.game.wire import ProtocolError
from autospire.policy.model import PolicyConfig, PolicyModel


def source_path(path: Path) -> Path:
    if path.is_file() or (path / "config.json").is_file():
        return path
    if (path / "model/config.json").is_file():
        return path / "model"
    checkpoints = sorted((path / "checkpoints").glob("step-*.pt"))
    if not checkpoints:
        raise ValueError(f"no compatible model or imitation checkpoint under {path}")
    return checkpoints[-1]


def load_policy(source: Path) -> PolicyModel:
    """Load an exported policy or a trusted, local imitation training snapshot."""
    if source.is_dir():
        model, loading = cast(tuple[PolicyModel, dict[str, Any]], PolicyModel.from_pretrained(
            source, local_files_only=True, output_loading_info=True,
        ))
        if any(loading.get(key) for key in (
            "missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs",
        )):
            raise ProtocolError(f"incomplete or incompatible imitation weights: {loading}")
        if not isinstance(model, PolicyModel):
            raise ProtocolError("not an AutoSpire policy")
        model.eval()  # type: ignore[no-untyped-call]
        return model
    state = torch.load(source, map_location="cpu", weights_only=True)
    if "policy_config" not in state or "model" not in state:
        raise ProtocolError("imitation checkpoint lacks policy_config/model")
    model = PolicyModel(PolicyConfig(**state["policy_config"]))
    model.load_state_dict(state["model"], strict=True)
    model.eval()  # type: ignore[no-untyped-call]
    return model
