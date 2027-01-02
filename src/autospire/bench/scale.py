"""Run a resumable V8 architecture sweep on one already available GPU."""

import argparse
import fcntl
import json
import shutil
import signal
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

import torch

from autospire.bench import environment
from autospire.bench.scale_report import select_profiles, write_report
from autospire.cli.common import StorageContext, compute_source_tree_digest, resolve_storage_backends
from autospire.config import PROJECT_CONFIG, ModelConfig, TrainingConfig, preset_paths, read_config
from autospire.engine import load_catalog
from autospire.json_types import JSONObject, write_json
from autospire.launcher import RUNTIME_ENV_DEFAULTS, clean_runtime_env
from autospire.representation.preview_parameters import inspect_preview_model
from autospire.runtime import require_free_threaded_runtime
from autospire.storage_layout import scale_benchmark_prefix

ROOT = Path(".local/runs/bench/scale")
MICRO_SEED = 123
_ONLINE = ("setup.json", "benchmark.json", "gpu-summary.json", "summary.txt")
ARTIFACTS = {
    "micro": ("micro.json",),
    "online": _ONLINE,
    "torch": (*_ONLINE, "cpu_profile.md", "self_cpu_time_total.txt", "self_device_time_total.txt"),
    "nsys": ("nsys_summary.json", "nsys_summary.md"),
    "ncu": ("ncu_summary.json", "ncu_summary.md"),
}


def models(project_config: Path = PROJECT_CONFIG) -> dict[str, ModelConfig]:
    base_model_path = preset_paths(project_config, model=None)["model"]
    base = ModelConfig.from_json(read_config(base_model_path))

    def variant(depth: int, width: int) -> ModelConfig:
        character = base.character_experts
        assert character
        ch = {256: 512, 384: 768, 512: 1024}[width]
        layers = base.scene_schedule[:depth]
        routed = min(len(layers), max(2, depth - 4))
        return replace(
            base, width=width, heads=width // 64, scene_schedule=layers,
            character_experts=replace(character, layers=layers[:routed], shared_width=4 * width - ch, expert_width=ch),
        )

    return {
        "A": base, "B": variant(8, 384), "C": variant(12, 256), "D": variant(8, 256),
        "E": replace(base, character_experts=None), "F": variant(8, 512),
    }


def _plan(args: argparse.Namespace, *, project_config: Path = PROJECT_CONFIG) -> JSONObject:
    training_path = preset_paths(project_config, training=None)["training"]
    training = read_config(training_path)
    training.update(curriculum=None, evaluation=None, criticWarmupRounds=0, rounds=args.rounds)
    parsed_training = TrainingConfig.from_json(training)
    vocab = load_catalog(Path(parsed_training.engine.fork))
    configs: JSONObject = {}
    variants = models(project_config)
    for name in args.cases:
        config = variants[name]
        preview = inspect_preview_model(config, training=True, vocabulary_size=vocab.table_size,
                                        critic_move_count=len(vocab.moves))
        configs[name] = config.to_json()
        print(f"{name} L{config.scene_layers} D{config.width} {'MoE' if config.character_experts else 'Dense'} "
              f"total={sum(preview.counts.values()):,} active={sum(preview.active_counts.values()):,}")
    print(f"micro batches={args.batches} repeats={args.repeats} seed={MICRO_SEED}")
    if not args.micro_only:
        print(f"online {training['groupsPerRound']}×{training['groupSize']} seed={training['trainingSeed']} warmup={args.warmup} "
              f"measured={args.rounds - args.warmup - 1} drain=1")
        if not args.skip_profile:
            print(f"profile A + fastest comparable alternative, tools={args.profiles}")
    return dict(models=configs, training=training, cases=args.cases, warmup=args.warmup,
                batches=args.batches, repeats=args.repeats, micro_seed=MICRO_SEED)


def _machine() -> JSONObject:
    require_free_threaded_runtime()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("bench scale requires a CUDA device with native BF16")
    return {**environment(), "uuid": str(torch.cuda.get_device_properties(0).uuid),
            "source": compute_source_tree_digest(Path.cwd())}


def _command(args: argparse.Namespace, stage: str, case: Path, out: Path) -> list[str]:
    python = [sys.executable, "-m"]
    model = ["--model", str(case / "model.json")]
    if stage == "micro":
        return [*python, "autospire.bench.scale_micro", *model, "--output", str(out),
                "--repeats", str(args.repeats), "--seed", str(MICRO_SEED), "--batches", *map(str, args.batches)]
    configs = [*model, "--training", str(case.parent / "training.json")]
    rounds = args.rounds if stage == "online" else args.warmup + 2
    window = ["--rounds", str(rounds), "--warmup", str(args.warmup), "--drain", "1"]
    if stage in ("ncu", "nsys"):
        limit = ["--kernel-regex", "triton|gemm|flash", "--launch-count", "40"] if stage == "ncu" else []
        return [*python, "autospire.bench.cuda_profile", stage, str(out), *window, *limit, "--extra", *configs]
    profile = ["--profile-update", "--cpu-profile"] if stage == "torch" else []
    return [*python, "autospire.bench", "online", str(out), *configs, *window, "--gpu-telemetry", "--diagnostics", *profile]


def _execute(cmd: list[str], *, env: dict[str, str]) -> None:
    subprocess.run(cmd, env=env, check=True)


def _step(args: argparse.Namespace, case: Path, stage: str) -> list[Path]:
    parent = case if stage in ("online", "micro") else case / "profile"
    dest = parent / stage
    files = [dest / file for file in ARTIFACTS[stage]]
    if dest.is_dir() and all(path.is_file() for path in files):
        print(f"[scale] {case.name} {stage} already complete", flush=True)
        return files
    if dest.exists():
        dest.rename(parent / f".incomplete-{stage}-{uuid4().hex}")
    if stage in ("nsys", "ncu") and not shutil.which(stage):
        raise RuntimeError(f"{stage} is not installed")
    parent.mkdir(parents=True, exist_ok=True)
    pending = parent / f".{stage}-{uuid4().hex}"
    print(f"[scale] {case.name} {stage} → {pending}", flush=True)
    # bench owns the telemetry stream. Suppress the second sampler normally started by training.
    env = clean_runtime_env(extra={
        **RUNTIME_ENV_DEFAULTS,
        "AUTOSPIRE_DEVICE": "cuda",
        "AUTOSPIRE_GPU_TELEMETRY": "0",
        "AUTOSPIRE_STORAGE": "",
        "AUTOSPIRE_DASHBOARD_STORAGE": "none",
        "AUTOSPIRE_NVTX": "0",
    })
    _execute(_command(args, stage, case, pending), env=env)
    for file in ARTIFACTS[stage]:
        if not (pending / file).is_file():
            raise RuntimeError(f"missing {pending / file}")
    pending.rename(dest)
    return files


def _archive(ctx: StorageContext, root: Path, files: list[Path]) -> None:
    prefix = scale_benchmark_prefix(root.name)
    items = [(p, f"{prefix}/{p.relative_to(root)}") for p in files if p.is_file()]
    if ctx.archive_remote:
        ctx.archive_remote.upload_files(items)
    elif ctx.local_root:
        for path, key in items:
            target = ctx.local_root / key
            if path.resolve() != target.resolve():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)


def _prepare(ctx: StorageContext, root: Path, plan: JSONObject) -> None:
    manifest = root / "plan.json"
    if manifest.exists():
        old = json.loads(manifest.read_bytes())
        if old["plan"] != plan:
            raise ValueError("machine, revision or plan changed; use a new experiment name")
    else:
        if any(root.iterdir()):
            raise ValueError(f"refusing to reuse {root} without a plan")
        write_json(manifest, {"id": uuid4().hex, "plan": plan})
    key = f"{scale_benchmark_prefix(root.name)}/plan.json"
    if ctx.archive_remote:
        previous = ctx.archive_remote.read_bytes_optional(key)
        if previous is None and ctx.archive_remote.prefix_exists(key.rsplit("/", 1)[0]):
            raise ValueError("archive already exists without a plan")
    elif ctx.local_root and (ctx.local_root / key).is_file():
        previous = (ctx.local_root / key).read_bytes()
    elif ctx.local_root and (ctx.local_root / key).parent.exists() and any((ctx.local_root / key).parent.iterdir()):
        raise ValueError("archive already exists without a plan")
    else:
        previous = None
    if previous is not None and previous != manifest.read_bytes():
        raise ValueError("archive belongs to another experiment; use a new name")
    _archive(ctx, root, [manifest])
    configs = plan["models"]
    assert isinstance(configs, dict)
    files = {root / "training.json": plan["training"]}
    files.update({root / name / "model.json": config for name, config in configs.items()})
    for path, value in files.items():
        path.parent.mkdir(exist_ok=True)
        if path.exists():
            if json.loads(path.read_bytes()) != value:
                raise ValueError(f"configuration changed at {path}")
        else:
            write_json(path, value)
    _archive(ctx, root, list(files))


def _sweep(args: argparse.Namespace, ctx: StorageContext, root: Path) -> int:
    failed: dict[str, str] = {}

    def run(name: str, stage: str) -> None:
        try:
            files = _step(args, root / name, stage)
        except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
            if isinstance(error, subprocess.CalledProcessError) and error.returncode in (-signal.SIGINT, 130):
                raise KeyboardInterrupt from error
            print(f"[scale] {name} {stage} failed: {error}", file=sys.stderr)
            failed[name] = stage
            return
        _archive(ctx, root, files)

    def report() -> None:
        write_report(root, args.cases, micro_only=args.micro_only, failed=failed)
        _archive(ctx, root, [root / "summary.json", root / "summary.md"])

    for name in args.cases:
        run(name, "micro")
    report()
    if not args.micro_only and "A" not in failed:
        for name in args.cases:
            if name not in failed:
                run(name, "online")
                report()
                if "A" in failed:
                    break
        if not args.skip_profile:
            for name in select_profiles(root, args.cases):
                for stage in args.profiles:
                    run(name, stage)
            report()
    print((root / "summary.md").read_text())
    return int(bool(failed))


def run_scale(args: argparse.Namespace) -> int:
    plan = _plan(args)
    if args.dry_run:
        return 0
    plan["machine"] = _machine()
    if not args.micro_only and not shutil.which("nvidia-smi"):
        raise RuntimeError("nvidia-smi is required for GPU telemetry")
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("another scale benchmark is still running in this checkout") from error
        root = ROOT / args.name
        root.mkdir(exist_ok=True)
        ctx = resolve_storage_backends(args.storage, "none")
        _prepare(ctx, root, plan)
        return _sweep(args, ctx, root)
