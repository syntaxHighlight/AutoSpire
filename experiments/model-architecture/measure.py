"""Measure full native histories without saving a trained model or changing the corpus."""

import argparse
import faulthandler
import json
import resource
import threading
import time
from pathlib import Path

import torch

from policy.scene_trace import SceneTraceConfig, SceneTracePolicy
from replay.playback.projection import boundary_projection
from training.data.dataset import TraceDataset

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", type=Path, required=True)
parser.add_argument("--index", type=int, default=0)
parser.add_argument("--device", default="mps")
parser.add_argument("--dimension", type=int, default=32)
parser.add_argument("--summary-tokens", type=int, default=2)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
torch.set_num_threads(4)
torch.manual_seed(7)
inputs = TraceDataset.prepare(
    args.dataset,
    boundary=lambda raw, a: boundary_projection(raw, ascension=a),
    measurement_only=True,
)
trajectory = inputs.trajectories[args.index]
config = SceneTraceConfig(
    inputs.vocabulary,
    dimension=args.dimension,
    heads=4,
    scene_layers=1,
    trace_layers=1,
    summary_tokens=args.summary_tokens,
)
model = SceneTracePolicy(config).to(args.device)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003)
peak = [0]
stop = threading.Event()


def sample():
    while not stop.wait(0.1):
        if args.device == "mps":
            peak[0] = max(peak[0], torch.mps.driver_allocated_memory())


thread = threading.Thread(target=sample, daemon=True)
thread.start()
started = time.perf_counter()
faulthandler.dump_traceback_later(60, repeat=True)
print(
    json.dumps(
        dict(stage="start", scenes=len(trajectory), dimension=args.dimension, device=args.device)
    ),
    flush=True,
)
try:
    initial_parameters = [p.detach().cpu().clone() for p in model.parameters()]
    result = model.supervise(model.encode([trajectory]))
    forward_loss = float(result.loss.detach())
    print(
        json.dumps(dict(stage="forward", seconds=time.perf_counter() - started, loss=forward_loss)),
        flush=True,
    )
    result.loss.backward()
    if float(result.loss.detach()) != forward_loss:
        raise RuntimeError("loss changed during backward; device computation failed")
    grad_norm = float(
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    )
    if grad_norm == 0:
        raise RuntimeError("random initialized supervised model has zero gradients")
    optimizer.step()
    if args.device == "mps":
        torch.mps.synchronize()
    changed = any(
        not torch.equal(before, p.detach().cpu())
        for before, p in zip(initial_parameters, model.parameters())
    )
    if not changed:
        raise RuntimeError("optimizer did not change parameters")
    report = dict(
        gradient_norm=grad_norm,
        parameters_changed=changed,
        status="passed",
        scenes=len(trajectory),
        effective_actions=result.action_count,
        choices=len(result.choices),
        loss=float(result.loss.detach()),
        seconds=time.perf_counter() - started,
    )
except Exception as exc:
    report = dict(
        status="failed",
        error=str(exc),
        seconds=time.perf_counter() - started,
        scenes=len(trajectory),
    )
finally:
    stop.set()
    thread.join()
    faulthandler.cancel_dump_traceback_later()
report.update(
    device=args.device,
    dimension=args.dimension,
    summary_tokens=args.summary_tokens,
    layers=dict(scene=1, trace=1),
    process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    sampled_peak_mps_driver_bytes=peak[0],
    source_fingerprint=inputs.fingerprint,
    purpose="resource measurement only; no trained checkpoint retained",
)
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report), flush=True)
