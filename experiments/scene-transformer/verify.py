"""One full loaded native-trajectory MPS integration check for Scene/Trace v4."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import resource
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

import torch

from policy.scene_trace import SceneTraceConfig, SceneTracePolicy
from replay.playback.projection import boundary_projection
from training.data.cache import (
    CachedTrajectories,
    identity,
    merged_vocabulary,
    preprocessing_version,
    write_trajectory,
)
from training.data.dataset import TraceDataset, _validated_steps
from training.trainer import evaluate, update

T = TypeVar('T')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='mps')
    parser.add_argument('--warmup-scenes', type=int, default=8)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(7)
    if args.device == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('MPS unavailable')

    def synchronize() -> None:
        if args.device == 'mps':
            torch.mps.synchronize()

    def timed(function: Callable[[], T]) -> tuple[T, float]:
        synchronize()
        started = time.perf_counter()
        result = function()
        synchronize()
        return result, time.perf_counter()-started

    def prepare_measurement() -> TraceDataset:
        # prepare() requires >=2 independent train/validation groups. This
        # explicitly single-source measurement has no split or training claim;
        # retain the exact source validation and public cache serialization/read.
        manifest_raw = (args.dataset/'trace-manifest.json').read_bytes()
        manifest = json.loads(manifest_raw)
        if manifest.get('format') != 'autospire-traces-v1' or manifest.get('training_eligible') is not False:
            raise ValueError('explicit measurement-only native manifest required')
        if len(manifest['runs']) != 1:
            raise ValueError('this integration probe expects exactly one measurement source')
        row = manifest['runs'][0]
        raw = (args.dataset/row['records']).read_bytes()
        if hashlib.sha256(raw).hexdigest() != row['sha256']:
            raise ValueError('measurement source hash mismatch')
        steps, orders = _validated_steps(row,json.loads(raw),
            lambda value,a: boundary_projection(value,ascension=a))
        cache = args.output.parent/'integration-cache'
        cache.mkdir(exist_ok=True)
        key = identity(row,b'',preprocessing_version(),measurement_only=True,validation_version=None)
        entry = write_trajectory(cache,key,row['run_hash'],steps,orders)
        return TraceDataset(CachedTrajectories(cache,(entry,)),(0,),(),
                            merged_vocabulary([entry]),hashlib.sha256(manifest_raw+raw).hexdigest())

    inputs, prepare_seconds = timed(prepare_measurement)
    trajectory, read_seconds = timed(lambda: inputs.trajectories[0])
    print(json.dumps(dict(stage='loaded',scenes=len(trajectory))),flush=True)
    config = SceneTraceConfig(inputs.vocabulary,dimension=16,heads=2,scene_layers=2,
                              trace_layers=1,summary_tokens=1,scene_loops=1,trace_loops=1)
    model = SceneTracePolicy(config).to(args.device)
    initial = {name:value.detach().cpu().clone() for name,value in model.state_dict().items()}
    prefix = trajectory[:args.warmup_scenes]
    # Warm kernels without changing the weights used for the measured update.
    model.train()
    update(model,[torch.optim.AdamW(model.parameters(),lr=.0003)],[[prefix]])
    evaluate(model,[prefix])
    model.load_state_dict(initial)
    model.zero_grad(set_to_none=True)
    del initial
    optimizer = torch.optim.AdamW(model.parameters(),lr=.0003)
    model.train()
    peak = [torch.mps.driver_allocated_memory() if args.device == 'mps' else 0]
    stop = threading.Event()

    def sample() -> None:
        while not stop.wait(.05):
            if args.device == 'mps':
                peak[0] = max(peak[0],torch.mps.driver_allocated_memory())

    thread = threading.Thread(target=sample,daemon=True)
    thread.start()
    try:
        print(json.dumps(dict(stage='training_started')),flush=True)
        training, training_seconds = timed(lambda: update(model,[optimizer],[[trajectory]]))
        print(json.dumps(dict(stage='training_complete',seconds=training_seconds)),flush=True)
        if not all(math.isfinite(float(value)) for value in training.values()):
            raise AssertionError('nonfinite training metric')
        gradients = [(name,parameter.grad) for name,parameter in model.named_parameters()
                     if parameter.grad is not None]
        bad_gradients = [name for name,gradient in gradients
                         if not bool(torch.isfinite(gradient).all())]
        if bad_gradients:
            raise AssertionError(f'nonfinite gradients: {bad_gradients}')
        finite_parameters = all(bool(torch.isfinite(parameter).all()) for parameter in model.parameters())
        if not finite_parameters:
            raise AssertionError('nonfinite parameter after update')
        metrics, evaluation_seconds = timed(lambda: evaluate(model,[trajectory]))
        print(json.dumps(dict(stage='evaluation_complete',seconds=evaluation_seconds)),flush=True)
        if not math.isfinite(metrics['loss']):
            raise AssertionError('nonfinite evaluation loss')
        model.eval()
        with torch.no_grad():
            memory = model.encode([prefix])
            expected = model.supervise(memory).scores.logits.detach().cpu()
            expected_actions = model.act_trajectory(memory)
        with tempfile.TemporaryDirectory(prefix='v4-roundtrip-',dir=args.output.parent) as directory:
            model.save_pretrained(directory)
            saved_config = json.loads((Path(directory)/'config.json').read_text())
            if saved_config['architecture'] != 'scene-trace-v4':
                raise AssertionError('wrong serialized architecture version')
            restored = SceneTracePolicy.from_pretrained(directory).to(args.device).eval()
            for name,value in model.state_dict().items():
                torch.testing.assert_close(value.cpu(),restored.state_dict()[name].cpu(),rtol=0,atol=0)
            with torch.no_grad():
                restored_memory = restored.encode([prefix])
                actual = restored.supervise(restored_memory).scores.logits.detach().cpu()
                actual_actions = restored.act_trajectory(restored_memory)
            torch.testing.assert_close(actual,expected,rtol=2e-4,atol=2e-5)
            if actual_actions != expected_actions:
                raise AssertionError('roundtrip changed complete prefix actions')
        source_files = ['src/encoding/scene_encoder.py','src/policy/scene_trace.py',
                        'src/policy/candidate_scoring.py','src/training/trainer.py',
                        'experiments/scene-transformer/verify.py']
        report: dict[str,Any] = dict(
            architecture='scene-trace-v4',device=args.device,torch=torch.__version__,seed=7,threads=2,
            dimension=16,heads=2,scene_layers=2,trace_layers=1,summary_tokens=1,
            scene_loops=1,trace_loops=1,fingerprint=inputs.fingerprint,
            manifest=json.loads((args.dataset/'trace-manifest.json').read_text()),
            source_files_sha256={name:hashlib.sha256(Path(name).read_bytes()).hexdigest()
                                 for name in source_files},
            scenes=len(trajectory),action_tokens=sum(len(step.action or ()) for step in trajectory),
            prepare_seconds=prepare_seconds,read_seconds=read_seconds,
            warmup_scenes=len(prefix),training_seconds=training_seconds,training=training,
            evaluation_seconds=evaluation_seconds,evaluation=metrics,
            finite_gradients=True,parameters_with_gradients=len(gradients),finite_parameters=True,
            roundtrip=dict(architecture=saved_config['architecture'],weights_bitwise_equal=True,
                prefix_scenes=len(prefix),prefix_logits_max_error=float(
                    (actual[torch.isfinite(actual)]-expected[torch.isfinite(expected)]).abs().max()),
                prefix_complete_actions_equal=True),
            limitations=['One fixed measurement-only path; no generalization or gameplay-quality evidence',
                'One measured full update/evaluation after small-prefix warmup; not a repeated performance comparison',
                'Loading excluded from update/evaluation; existing loader and metric reduction unchanged',
                'RSS high-water and sampled MPS driver memory overlap and must not be added'],
        )
    finally:
        stop.set()
        thread.join()
    report['sampled_mps_driver_peak_bytes'] = peak[0]
    report['process_peak_rss_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)


if __name__ == '__main__':
    main()
