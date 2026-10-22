"""Bounded CPU diagnosis of native Scene/action projection input shapes.

Example: PYTHONPATH=src uv run --project . python
scripts/benchmarks/training_shapes.py --output /tmp/training-shapes.json

Uses whole, deterministically selected admitted trajectories. Trace execution is
bypassed after observing its input, so this is neither timing nor a numerics
benchmark. Run the same script with a baseline PYTHONPATH for a shape comparison.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from unittest.mock import patch

import torch
from gdn2 import Inputs, load_inputs
from torch import Tensor, nn

from encoding.arrays import ArraySceneInput
from encoding.scene_encoder import SceneVectors
from encoding.scene_input import BLOCK_ORDER
from policy.scene_trace import SceneTracePolicy
from training.config import DEFAULT_CONFIG, parse_args
from training.model_setup import configure_model_runtime, model_config


@dataclass
class Shapes:
    calls: int = 0
    values: set[tuple[tuple[int, ...], str]] = field(default_factory=set)

    def capture(self, _module: nn.Module, inputs: tuple[object, ...]) -> None:
        if inputs and isinstance(inputs[0], Tensor):
            value = inputs[0]
            self.calls += 1
            self.values.add((tuple(value.shape), str(value.dtype)))

    def report(self) -> dict[str, object]:
        ranks: dict[str, object] = {}
        for rank in sorted({len(shape) for shape, _ in self.values}):
            shapes = [shape for shape, _ in self.values if len(shape) == rank]
            axes = [sorted({shape[axis] for shape in shapes}) for axis in range(rank)]
            ranks[str(rank)] = dict(
                variants=len(shapes),
                axes=[dict(count=len(axis), minimum=min(axis), maximum=max(axis),
                           **({'values': axis} if len(axis) <= 8 else {})) for axis in axes],
            )
        return dict(calls=self.calls, variants=len(self.values),
                    dtypes=sorted({dtype for _, dtype in self.values}), ranks=ranks)


def trace_identity(inputs: Tensor, padding: Tensor) -> Tensor:
    """Observe Trace dimensions without CPU reference recurrence overhead."""
    return inputs


def selection_report(inputs: Inputs) -> dict[str, object]:
    """Keep reproducible source bindings without repeating vocabulary tables."""
    identity = inputs.identity
    return dict(
        dataset_identity=identity['dataset_identity'], vocabulary=identity['vocabulary'],
        sha256=identity['sha256'], partition=identity['partition'],
        selection=identity['selection'], skipped_candidates=identity['skipped_candidates'],
        selected=[dict(partition=item['partition'], run_hash=item['row']['run_hash'],
                       payload_sha256=item['entry']['sha256'],
                       trace_tokens=item['trace_tokens'],
                       complete_actions=item['complete_actions'],
                       effective_actions=item['effective_actions'])
                  for item in identity['selected']],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--data', type=Path, default=Path('.local/data/replay-traces-all'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--label', default='scene-and-action-padding-candidate')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--train-trajectories', type=int, default=4)
    parser.add_argument('--max-candidates', type=int, default=32)
    args = parser.parse_args()
    if args.train_trajectories < 1 or args.max_candidates < args.train_trajectories:
        parser.error('positive train-trajectories and sufficient max-candidates are required')
    # Reuse the admitted whole-trajectory selection and independent holdout from
    # the complete-update benchmark. The held-out row is read, never evaluated.
    args.validation_trajectories = 1
    inputs = load_inputs(args)
    runtime = parse_args(['--config', str(args.config)])
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    model = SceneTracePolicy(model_config(runtime, inputs.vocabulary)).eval()
    configure_model_runtime(model, runtime)
    observed: defaultdict[str, Shapes] = defaultdict(Shapes)
    scene_batches: list[tuple[int, int, int, int]] = []
    encode_arrays = model.scene.forward_arrays

    def encode_scenes(values: Sequence[ArraySceneInput], *,
                      padded_entities: int | None = None) -> SceneVectors:
        real_maximum = max(len(value.references) for value in values)
        physical = real_maximum if padded_entities is None else padded_entities
        scene_batches.append((len(values), real_maximum, physical,
                              sum(len(value.references) for value in values)))
        # Baseline sources call this adapter without the new keyword, so the
        # same tool also runs against the archived baseline encoder signature.
        if padded_entities is None:
            return encode_arrays(values)
        return encode_arrays(values, padded_entities=padded_entities)

    handles = []
    for name, module in model.named_modules():
        if isinstance(module, (nn.Linear, nn.MultiheadAttention)):
            callback: Callable[[nn.Module, tuple[object, ...]], None] = observed[name].capture
            handles.append(module.register_forward_pre_hook(callback))
    handles.append(model.trace.register_forward_pre_hook(observed['trace_input'].capture))
    try:
        with patch.object(model.trace, 'forward', side_effect=trace_identity), (
            patch.object(model.scene, 'forward_arrays', side_effect=encode_scenes)
        ), (
            torch.no_grad()
        ), torch.autocast('cpu', dtype=torch.bfloat16):
            for trajectory in inputs.train:
                result = model.supervise(model.encode([trajectory]))
                if not torch.isfinite(result.loss + result.value_loss):
                    raise ValueError('nonfinite loss in shape survey')
    finally:
        for handle in handles:
            handle.remove()
    report = dict(
        label=args.label,
        diagnostic_only=True,
        note='CPU BF16 no-grad; whole Scene/action paths; Trace bypassed after input hook. '
             'Shape variants are input metadata, not MPS compilation counts or timing.',
        config=str(args.config),
        seed=args.seed,
        selection=selection_report(inputs),
        scene_batches=dict(
            calls=len(scene_batches),
            padding_applied=any(physical > maximum
                                for _, maximum, physical, _ in scene_batches),
            physical_shapes=sorted({(size, physical) for size, _, physical, _ in scene_batches}),
            real_entities=sum(real for _, _, _, real in scene_batches),
            physical_entity_slots=sum(size * physical for size, _, physical, _ in scene_batches),
            attention_cells=sum(size * runtime.heads * (
                physical + runtime.summary_tokens + len(BLOCK_ORDER) + 1
            )**2 for size, _, physical, _ in scene_batches),
            note='Observed real Scenes only; no dummy Scene rows. Physical widths come '
                 'from the actual policy dispatch, including oversized singleton fallback.',
        ),
        modules={name: values.report() for name, values in sorted(observed.items())
                 if values.calls},
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(f'Wrote {len(report["modules"])} module shape summaries to {args.output}')


if __name__ == '__main__':
    main()
