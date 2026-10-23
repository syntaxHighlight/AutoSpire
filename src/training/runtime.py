"""Apply process-wide MPS options before importing PyTorch.

These settings cannot be safely changed inside an existing Torch process.
Unset YAML values inherit the launch environment; explicit settings override it.
"""

import argparse
import math
import os
import sys
from collections.abc import Mapping

MPS_BOOLEAN_ENVIRONMENT = {
    "prefer_metal": "PYTORCH_MPS_PREFER_METAL",
    "fast_math": "PYTORCH_MPS_FAST_MATH",
    "fallback": "PYTORCH_ENABLE_MPS_FALLBACK",
}
MPS_RATIO_ENVIRONMENT = {
    "high_watermark_ratio": "PYTORCH_MPS_HIGH_WATERMARK_RATIO",
    "low_watermark_ratio": "PYTORCH_MPS_LOW_WATERMARK_RATIO",
}
_applied_environment: dict[str, str | None] | None = None


def add_mps_arguments(parser: argparse.ArgumentParser) -> None:
    """Share nullable runtime overrides with the training and benchmark CLIs."""
    for option in MPS_BOOLEAN_ENVIRONMENT:
        parser.add_argument("--mps-" + option.replace("_", "-"),
                            action=argparse.BooleanOptionalAction, default=None,
                            help="Override the MPS launch environment; omitted inherits YAML/environment")
    for option in MPS_RATIO_ENVIRONMENT:
        parser.add_argument("--mps-" + option.replace("_", "-"), type=float, default=None,
                            help="MPS allocator ratio, not a process memory limit")


def validate_mps_options(args: argparse.Namespace) -> None:
    for option in MPS_BOOLEAN_ENVIRONMENT:
        value: object = getattr(args, "mps_" + option, None)
        if value is not None and type(value) is not bool:
            raise ValueError(f"mps.{option} must be a boolean or null")
    ratios: dict[str, float | None] = {}
    for option in MPS_RATIO_ENVIRONMENT:
        value = getattr(args, "mps_" + option, None)
        if value is None:
            ratios[option] = None
        elif (type(value) not in (int, float) or not isinstance(value, (int, float))
              or not math.isfinite(value) or not 0 <= value <= 2):
            raise ValueError(f"mps.{option} must be finite and in [0, 2], or null")
        else:
            ratios[option] = float(value)
    high, low = ratios["high_watermark_ratio"], ratios["low_watermark_ratio"]
    if high is not None and low is not None and high != 0 and low > high:
        raise ValueError("mps.low_watermark_ratio must not exceed the nonzero high_watermark_ratio")


def _validate_environment_ratios(environment: Mapping[str, str | None]) -> None:
    ratios = {}
    for option, default in (("high_watermark_ratio", 1.7), ("low_watermark_ratio", 1.4)):
        name = MPS_RATIO_ENVIRONMENT[option]
        text = environment[name]
        try:
            value = default if text is None else float(text)
        except ValueError as error:
            raise ValueError(f"{name} must be a finite number in [0, 2]") from error
        if not math.isfinite(value) or not 0 <= value <= 2:
            raise ValueError(f"{name} must be a finite number in [0, 2]")
        ratios[option] = value
    high, low = ratios["high_watermark_ratio"], ratios["low_watermark_ratio"]
    if high != 0 and low > high:
        raise ValueError("Effective MPS low watermark exceeds the high watermark; "
                         "set both ratios, including any inherited environment values")


def mps_environment() -> dict[str, str | None]:
    """Capture exact launch values, including absence rather than guessed defaults."""
    return {name: os.environ.get(name) for name in (
        *MPS_BOOLEAN_ENVIRONMENT.values(), *MPS_RATIO_ENVIRONMENT.values(),
    )}


def apply_mps_environment(args: argparse.Namespace) -> dict[str, str | None]:
    """Apply once before Torch import; reject late configuration rather than ignore it.

    CPU/CUDA operations leave the MPS environment untouched. Repeating the same
    early-applied configuration is safe (main delegates to run).
    """
    global _applied_environment
    validate_mps_options(args)
    environment = mps_environment()
    if args.device != "mps" or getattr(args, "analyze", False) or getattr(args, "inspect", False):
        return environment
    explicit = False
    for option, name in (*MPS_BOOLEAN_ENVIRONMENT.items(), *MPS_RATIO_ENVIRONMENT.items()):
        value: object = getattr(args, "mps_" + option, None)
        if value is not None:
            explicit = True
            # PyTorch 2.14 checks prefer_metal by presence, even if its value is
            # '0'. Removing false flags also disables fast math and fallback.
            environment[name] = None if value is False else "1" if value is True else str(value)
    _validate_environment_ratios(environment)
    if "torch" in sys.modules:
        if explicit and (_applied_environment != environment or mps_environment() != environment):
            raise RuntimeError("MPS options must be applied before importing torch; "
                               "start a fresh process through python -m cli.train, or call "
                               "apply_mps_environment(args) before importing torch")
        return environment
    for name, value in environment.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value
    _applied_environment = environment.copy()
    return environment
