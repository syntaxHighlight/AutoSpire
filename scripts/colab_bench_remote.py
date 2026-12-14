"""Remote Colab benchmark & audit runner invoked by scripts/colab_bench.py."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path

GPU_TAG = os.environ.get("SIM003_GPU", "L4").upper()
ROOT = Path("/content/autospire")
RESULTS_PATH = Path("/content/sim003-results.json")


def run_cmd(
    cmd: str,
    *,
    cwd: Path = ROOT,
    env: dict[str, str] | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    print(f"\n>>> [{GPU_TAG}] {cmd}", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        ["bash", "-lc", cmd],
        cwd=str(cwd),
        env=merged_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    dt = time.perf_counter() - t0
    print(f"<<< [{GPU_TAG}] exit={rc} ({dt:.1f}s)", flush=True)
    if check and rc != 0:
        raise RuntimeError(f"Command failed (rc={rc}): {cmd}")
    return subprocess.CompletedProcess(cmd, rc)


def write_training_yaml(
    path: Path,
    *,
    rounds: int,
    groups: int,
    group_size: int,
    concurrency: int,
    batch_size: int,
    in_flight: int,
) -> None:
    text = f"""rounds: {rounds}
groupsPerRound: {groups}
groupSize: {group_size}
trainingSeed: 20261212

rolloutCharacters: [Ironclad, Silent, Defect, Regent, Necrobinder]
curriculum:
  maxAscension: 10
  promotionWinRate: 0.5
  consecutivePasses: 2
  frontierMinFraction: 0.5
  retentionFraction: 0.25
  roleSampling:
    explorationFraction: 0.25
    groupsPerWindow: 4

rolloutConcurrency: {concurrency}
rolloutBatchSize: {batch_size}
rolloutBatchWaitMilliseconds: 2
rolloutBatchWorkLimit: 262144
onlineMaximumInFlight: {in_flight}
maxPolicyLag: 0
trainingMemoryBudgetMiB: 18432
behaviorLogProbabilityTolerance: 0.005

optimizer: muon
learningRate: 0.0003
weightDecay: 0.01
maxGradNorm: 3.0
learningRateSchedule: constant
warmupUpdates: 4

ppoClipEpsilon: 0.2
updateEpochs: 1
policyReduction: balancedByPhase
advantageNormFloor: 0.02
combatEntropyWeight: 0.005
betweenCombatEntropyWeight: 0.008

criticValueWeight: 1.0
criticValueReduction: balancedByPhase
criticWarmupRounds: 0
combatCreditWeight: 0.5
betweenCombatCreditWeight: 0.5
combatLambda: 0.95
betweenCombatLambda: 0.9

differenceWeight: 1.0
differenceGradCap: 0.2
sceneEncoderEmaDecay: 0.98

engine:
  fork: vendor/spire-sim
  character: Ironclad
  ascension: 0
  actPool: standard_unlocked
  locale: en
  decisionBudget: 1500
  timeoutSeconds: 180

evaluation:
  everyRounds: 100
  seeds: {{prefix: sim003, count: 2}}
"""
    path.write_text(text, encoding="utf-8")


def write_81m_model_yaml(path: Path) -> None:
    base = (ROOT / "configs/models/scene-52m-mingru-critic.yaml").read_text(encoding="utf-8")
    scaled = (
        base.replace("width: 384", "width: 448")
        .replace("heads: 12", "heads: 14")
        .replace("sharedWidth: 320", "sharedWidth: 384")
        .replace("expertWidth: 640", "expertWidth: 768")
    )
    path.write_text(scaled, encoding="utf-8")


def parse_events(exp_dir: Path) -> dict[str, object]:
    events_file = exp_dir / "events.jsonl"
    rounds: list[dict[str, object]] = []
    started: dict[str, object] = {}
    for line in events_file.read_text(encoding="utf-8").splitlines():
        ev = json.loads(line)
        if ev.get("type") == "rloo_started":
            started = {
                "params": ev.get("parameter_count"),
                "active_params": ev.get("active_parameter_count"),
                "critic_move_count": ev.get("critic_move_count"),
            }
        elif ev.get("type") == "rloo_round_committed":
            summary = ev.get("summary") or {}
            metrics_path = ev.get("metrics")
            max_logp_err = None
            mean_logp_err = None
            if isinstance(metrics_path, str) and Path(metrics_path).is_file():
                m = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
                max_logp_err = m.get("max_behavior_log_probability_error")
                mean_logp_err = m.get("mean_behavior_log_probability_error")
            rounds.append({
                "round": ev.get("round"),
                "decisions": ev.get("committed_policy_decisions"),
                "dec_per_s": round(float(ev.get("committed_policy_decisions_per_second") or 0.0), 1),
                "capture_s": round(float(summary.get("capture_seconds") or 0.0), 2),
                "update_s": round(float(summary.get("update_seconds") or 0.0), 2),
                "round_s": round(float(ev.get("round_wall_seconds") or 0.0), 2),
                "peak_vram_gib": round(float(ev.get("round_peak_mlx_active_bytes") or 0.0) / (1024**3), 2),
                "max_logp_err": max_logp_err,
                "mean_logp_err": mean_logp_err,
            })
    return {"started": started, "rounds": rounds}


def run_bench(
    name: str,
    model_yaml: Path,
    train_yaml: Path,
    *,
    debug_validation: bool = False,
    cuda_graph: bool = True,
) -> dict[str, object]:
    exp_dir = Path(f"/content/runs/{name}")
    if exp_dir.exists():
        shutil.rmtree(exp_dir)
    flag = "--debug-validation" if debug_validation else ""
    cg = "1" if cuda_graph else "0"
    cmd = (
        f"source .local/runtime/colab-env.sh && "
        f"AUTOSPIRE_CUDA_GRAPH={cg} uv run --no-sync autospire train "
        f"--model {model_yaml} --training {train_yaml} {flag} {exp_dir}"
    )
    t0 = time.perf_counter()
    run_cmd(cmd)
    wall = time.perf_counter() - t0
    parsed = parse_events(exp_dir)
    parsed["wall_s"] = round(wall, 2)
    parsed["cuda_graph"] = cuda_graph
    parsed["debug_validation"] = debug_validation
    print(f"=== BENCH {name}: {json.dumps(parsed)}", flush=True)
    return parsed


def main() -> None:
    results: dict[str, object] = {"gpu_tag": GPU_TAG, "benchmarks": {}}
    skip_prepare = os.environ.get("SIM003_SKIP_PREPARE") == "1"

    if not skip_prepare:
        if ROOT.exists():
            shutil.rmtree(ROOT)
        ROOT.mkdir(parents=True, exist_ok=True)
        run_cmd("tar -xzf /content/autospire-bench.tar.gz -C /content/autospire", cwd=Path("/content"))

    gpu_name = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], text=True
    ).strip()
    results["gpu_name"] = gpu_name
    results["cpu_count"] = os.cpu_count()
    print(f"Hardware: GPU={gpu_name} | vCPU={results['cpu_count']}", flush=True)

    if not skip_prepare:
        t0 = time.perf_counter()
        run_cmd("bash scripts/prepare_colab.sh cuda")
        results["prepare_s"] = round(time.perf_counter() - t0, 1)

        run_cmd(
            "source .local/runtime/colab-env.sh && "
            "uv run --with pytest pytest -q tests/autospire/test_cuda_graph.py "
            "tests/autospire/test_rust_engine.py tests/kernels/"
        )
    results["pytest_passed"] = True

    cfg_dir = Path("/content/bench-cfgs")
    cfg_dir.mkdir(parents=True, exist_ok=True)
    model_53m = ROOT / "configs/models/scene-52m-mingru-critic.yaml"
    model_81m = cfg_dir / "model-81m.yaml"
    write_81m_model_yaml(model_81m)

    benches: dict[str, object] = {}
    if GPU_TAG == "L4":
        t_audit = cfg_dir / "l4-32x4-2r.yaml"
        write_training_yaml(t_audit, rounds=2, groups=8, group_size=4, concurrency=32, batch_size=32, in_flight=32)
        benches["53m_32x4_audit_cg_on"] = run_bench(
            "l4_53m_32x4_audit_cg_on", model_53m, t_audit, debug_validation=True, cuda_graph=True
        )

        t_32 = cfg_dir / "l4-32x4-3r.yaml"
        write_training_yaml(t_32, rounds=3, groups=8, group_size=4, concurrency=32, batch_size=32, in_flight=32)
        benches["53m_32x4_cg_on"] = run_bench(
            "l4_53m_32x4_cg_on", model_53m, t_32, debug_validation=False, cuda_graph=True
        )
        benches["53m_32x4_cg_off"] = run_bench(
            "l4_53m_32x4_cg_off", model_53m, t_audit, debug_validation=False, cuda_graph=False
        )

        t_64 = cfg_dir / "l4-64x4-3r.yaml"
        write_training_yaml(t_64, rounds=3, groups=16, group_size=4, concurrency=64, batch_size=64, in_flight=64)
        benches["53m_64x4_cg_on"] = run_bench(
            "l4_53m_64x4_cg_on", model_53m, t_64, debug_validation=False, cuda_graph=True
        )
    else:
        tag = GPU_TAG.lower()
        t_32 = cfg_dir / f"{tag}-32x4-3r.yaml"
        write_training_yaml(t_32, rounds=3, groups=8, group_size=4, concurrency=32, batch_size=32, in_flight=32)
        benches["53m_32x4_cg_on"] = run_bench(
            f"{tag}_53m_32x4_cg_on", model_53m, t_32, debug_validation=False, cuda_graph=True
        )

        t_64 = cfg_dir / f"{tag}-64x4-3r.yaml"
        write_training_yaml(t_64, rounds=3, groups=16, group_size=4, concurrency=64, batch_size=64, in_flight=64)
        benches["53m_64x4_cg_on"] = run_bench(
            f"{tag}_53m_64x4_cg_on", model_53m, t_64, debug_validation=False, cuda_graph=True
        )

        t_81 = cfg_dir / f"{tag}-81m-32x4-2r.yaml"
        write_training_yaml(t_81, rounds=2, groups=8, group_size=4, concurrency=32, batch_size=32, in_flight=32)
        benches["81m_32x4_audit_cg_on"] = run_bench(
            f"{tag}_81m_32x4_audit_cg_on", model_81m, t_81, debug_validation=True, cuda_graph=True
        )

    results["benchmarks"] = benches
    RESULTS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\n=== FINAL BENCH SUMMARY ===", flush=True)
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
