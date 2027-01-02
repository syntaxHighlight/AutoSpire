"""Pure stdlib storage layout constants, S3 key builders, and identifier validators.

Kept free of PyTorch, NumPy, and `autospire.training` imports so controller-only
CLI and storage modules never pull training code into `sys.modules`.
"""

from __future__ import annotations

import re

MANIFEST_NAME = "checkpoint.json"
WEIGHTS_NAME = "model.pt"
EMA_WEIGHTS_NAME = "ema_model.pt"
OPTIMIZER_NAME = "optimizer.pt"
CHECKPOINT_FILES: tuple[str, str, str] = (WEIGHTS_NAME, OPTIMIZER_NAME, MANIFEST_NAME)
CHECKPOINT_FILES_SET: frozenset[str] = frozenset(CHECKPOINT_FILES)
READONLY_FILES: tuple[str, str] = (WEIGHTS_NAME, MANIFEST_NAME)
READONLY_FILES_SET: frozenset[str] = frozenset(READONLY_FILES)
CHECKPOINT_SCAN_FILES: frozenset[str] = CHECKPOINT_FILES_SET | {EMA_WEIGHTS_NAME}

ROUND_DIR_RE = re.compile(r"round-(0|[1-9][0-9]*)")
S3_BUCKET_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{1,61}[A-Za-z0-9]$")
SAFE_SEGMENT_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")

EXPERIMENTS_PREFIX = "experiments"
BENCH_PREFIX = "bench"
BOOTSTRAP_PREFIX = "bootstrap"
DASHBOARD_META_PREFIX = "dashboard/meta"
DASHBOARD_RUNS_PREFIX = "dashboard/runs"
DASHBOARD_MODELS_PREFIX = "dashboard/models"

RESERVED_EXPERIMENT_NAMES: frozenset[str] = frozenset({
    BENCH_PREFIX,
    BOOTSTRAP_PREFIX,
    "colab-cache",
    "dashboard",
})

_BENCH_PANEL_PREFIX = "bench--"
_EXP_PANEL_ESCAPE_PREFIX = "exp--"


def validate_safe_segment(value: str, label: str = "name") -> str:
    """Validate a single URL/path-safe storage segment (no slashes or '..')."""
    cleaned = value.strip()
    if not SAFE_SEGMENT_RE.fullmatch(cleaned) or ".." in cleaned:
        raise ValueError(f"Invalid {label}: {value!r}")
    return cleaned


def validate_experiment_name(name: str) -> str:
    cleaned = validate_safe_segment(name, "experiment name")
    if cleaned in RESERVED_EXPERIMENT_NAMES:
        raise ValueError(f"Invalid experiment name: {name!r}")
    return cleaned


def validate_benchmark_name(name: str) -> str:
    return validate_safe_segment(name, "benchmark name")


def validate_panel_key(key: str) -> str:
    return validate_safe_segment(key, "panel key")


def validate_bootstrap_name(name: str) -> str:
    cleaned = name.strip().strip("/")
    if not cleaned or ".." in cleaned.split("/"):
        raise ValueError(f"Invalid bootstrap dataset name: {name!r}")
    return cleaned


def _sanitize_panel_segment(raw: str) -> str:
    sanitized = re.sub(r"[^a-zA-Z0-9._-]", "_", raw)
    while ".." in sanitized:
        sanitized = sanitized.replace("..", "_")
    if not sanitized or not sanitized[0].isalnum():
        sanitized = f"r{sanitized}"
    return sanitized


def dashboard_run_key(experiment: str, run_id: str = "") -> str:
    """Flat, URL-safe key under dashboard/meta/ and dashboard/runs/.

    Benchmarks live in the ``bench--`` namespace while non-benchmark keys
    whose sanitized form starts with ``bench--`` or ``exp--`` are prefixed
    with ``exp--`` so training experiments and benchmarks never collide.
    """
    if experiment == BENCH_PREFIX and run_id:
        return f"{_BENCH_PANEL_PREFIX}{_sanitize_panel_segment(run_id)}"
    if experiment and run_id:
        raw = f"{experiment}--{run_id}"
    else:
        raw = experiment or run_id
    sanitized = _sanitize_panel_segment(raw)
    if sanitized.startswith((_BENCH_PANEL_PREFIX, _EXP_PANEL_ESCAPE_PREFIX)):
        return f"{_EXP_PANEL_ESCAPE_PREFIX}{sanitized}"
    return sanitized


def dashboard_meta_key(panel_key: str) -> str:
    return f"{DASHBOARD_META_PREFIX}/{panel_key}.json"


def dashboard_run_series_key(panel_key: str) -> str:
    return f"{DASHBOARD_RUNS_PREFIX}/{panel_key}.json.gz"


def dashboard_model_key(panel_key: str) -> str:
    return f"{DASHBOARD_MODELS_PREFIX}/{panel_key}.json"


def dashboard_panel_keys(panel_key: str) -> tuple[str, str, str]:
    return (
        dashboard_meta_key(panel_key),
        dashboard_run_series_key(panel_key),
        dashboard_model_key(panel_key),
    )


def experiment_prefix(experiment: str) -> str:
    return f"{EXPERIMENTS_PREFIX}/{experiment}"


def experiment_checkpoints_prefix(experiment: str) -> str:
    return f"{EXPERIMENTS_PREFIX}/{experiment}/checkpoints"


def experiment_round_prefix(experiment: str, round_number: int) -> str:
    return f"{EXPERIMENTS_PREFIX}/{experiment}/checkpoints/round-{round_number}"


def experiment_round_file_key(experiment: str, round_number: int, filename: str) -> str:
    return f"{EXPERIMENTS_PREFIX}/{experiment}/checkpoints/round-{round_number}/{filename}"


def experiment_runs_prefix(experiment: str) -> str:
    return f"{EXPERIMENTS_PREFIX}/{experiment}/runs"


def experiment_run_prefix(experiment: str, run_id: str) -> str:
    return f"{EXPERIMENTS_PREFIX}/{experiment}/runs/{run_id}"


def experiment_eval_prefix(experiment: str, run_id: str) -> str:
    return f"{EXPERIMENTS_PREFIX}/{experiment}/eval/{run_id}"


def benchmark_prefix(name: str) -> str:
    return f"{BENCH_PREFIX}/{name}"


def scale_benchmark_prefix(name: str) -> str:
    return f"{BENCH_PREFIX}/scale/{name}"


def bootstrap_prefix(name: str) -> str:
    return f"{BOOTSTRAP_PREFIX}/{validate_bootstrap_name(name)}"
