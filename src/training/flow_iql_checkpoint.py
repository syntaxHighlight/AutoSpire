"""Flow/IQL workflow progress and identity-bound checkpoint restoration.

Checkpoint fields and RNG streams are shared by bounded stops, memory guard
stops, and evaluation continuation. Atomic storage stays in training.checkpoints.
"""

import argparse
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch import Tensor

from policy.contracts import schema_fingerprint
from policy.flow_iql import FlowIQLModel
from policy.iql import QTargetEMA
from training.checkpoints import atomic_save_checkpoint
from training.config import resolved_config
from training.data.dataset import TraceDataset
from training.flow_iql_learning import BoundData, make_target
from training.model_setup import model_config

# The workflow identity is also part of its signature. V2 binds the independent
# pre-RMSNorm/SwiGLU Scene blocks in Flow before restoring weights or optimizers.
WORKFLOW_VERSION = 'shared-flow-iql-training-v2'
STAGES = ('bc', 'mc', 'joint')


@dataclass
class Progress:
    stage_index: int = 0
    epoch: int = 0
    update_index: int = 0
    global_updates: int = 0
    completed_stages: list[str] = field(default_factory=list)
    history: list[dict[str, object]] = field(default_factory=list)
    validations: list[dict[str, object]] = field(default_factory=list)
    phase: str = 'training'

    @property
    def stage(self) -> str:
        return STAGES[self.stage_index] if self.stage_index < len(STAGES) else 'complete'


def _mapping(value: object) -> dict[str, object]:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValueError('invalid workflow checkpoint mapping')
    return {key: item for key, item in value.items()}


def _integer(value: object) -> int:
    if type(value) is not int or not isinstance(value, int) or value < 0:
        raise ValueError('invalid workflow checkpoint position')
    return value


def _restore_rng(state: Mapping[str, object], device: str, generator: torch.Generator) -> None:
    rng, flow = state['rng'], state['flow_rng']
    if not isinstance(rng, Tensor) or not isinstance(flow, Tensor):
        raise ValueError('invalid workflow RNG checkpoint')
    torch.set_rng_state(rng)
    generator.set_state(flow)
    python_rng = state['python_rng']
    if not isinstance(python_rng, tuple):
        raise ValueError('invalid workflow Python RNG checkpoint')
    random.setstate(python_rng)
    if device == 'mps':
        device_rng = state['device_rng']
        if not isinstance(device_rng, Tensor):
            raise ValueError('invalid MPS RNG checkpoint')
        torch.mps.set_rng_state(device_rng)
    elif device == 'cuda':
        device_rng = state['device_rng']
        if not isinstance(device_rng, list) or any(not isinstance(item, Tensor) for item in device_rng):
            raise ValueError('invalid CUDA RNG checkpoint')
        torch.cuda.set_rng_state_all(device_rng)


def _signature(args: argparse.Namespace, inputs: TraceDataset, data: BoundData,
               cohort: tuple[int, ...]) -> dict[str, object]:
    configuration = resolved_config(args)
    return dict(workflow=WORKFLOW_VERSION, model=model_config(args, inputs.vocabulary).to_dict(),
                dataset=inputs.fingerprint, sidecar=data.sidecar_identity,
                train=cohort, dev=inputs.validation, split=inputs.partition, schema=schema_fingerprint(),
                training=configuration['training'], optimizer=configuration['optimizer'],
                lr_schedule=configuration['lr_schedule'], precision=args.precision,
                evaluation=configuration['evaluation'],
                device=args.device, smoke=bool(args.smoke))


def restore_training_state(
    state: Mapping[str, object], model: FlowIQLModel,
    optimizers: Sequence[torch.optim.Optimizer],
    schedulers: Sequence[torch.optim.lr_scheduler.LRScheduler], *,
    args: argparse.Namespace, generator: torch.Generator,
) -> tuple[Progress, QTargetEMA[FlowIQLModel] | None]:
    """Restore learning state before handing progress back to the stage loop."""
    progress = Progress()
    ema: QTargetEMA[FlowIQLModel] | None = None
    model.load_state_dict(_mapping(state['model']))
    for key, owners in (('optimizers', optimizers), ('schedulers', schedulers)):
        saved = state[key]
        if not isinstance(saved, list) or len(saved) != len(owners):
            raise ValueError('workflow optimizer/scheduler state differs')
        if key == 'optimizers':
            for optimizer, saved_state in zip(optimizers, saved, strict=True):
                optimizer.load_state_dict(_mapping(saved_state))
        else:
            for scheduler, saved_state in zip(schedulers, saved, strict=True):
                scheduler.load_state_dict(_mapping(saved_state))
    stage = state['stage']
    if not isinstance(stage, str) or stage not in (*STAGES, 'complete'):
        raise ValueError('invalid workflow stage')
    progress.stage_index = (*STAGES, 'complete').index(stage)
    progress.epoch = _integer(state['epoch'])
    progress.update_index = _integer(state['update_index'])
    progress.global_updates = _integer(state['global_updates'])
    completed = state['completed_stages']
    if completed != list(STAGES[:progress.stage_index]):
        raise ValueError('inconsistent completed workflow stages')
    progress.completed_stages = list(STAGES[:progress.stage_index])
    phase = state['phase']
    if phase not in ('training', 'evaluation', 'complete') or not isinstance(phase, str):
        raise ValueError('invalid workflow phase')
    progress.phase = phase
    history = state['history']
    if not isinstance(history, list):
        raise ValueError('invalid workflow metric history')
    progress.history = [_mapping(item) for item in history]
    validations = state['validations']
    if not isinstance(validations, list):
        raise ValueError('invalid workflow development metric history')
    progress.validations = [_mapping(item) for item in validations]
    if progress.stage_index >= 2:
        ema = make_target(model, args)
        ema.load_state_dict(_mapping(state['ema']))
    _restore_rng(state, args.device, generator)
    return progress, ema


def load_checkpoint(path: Path) -> dict[str, object]:
    return _mapping(torch.load(path, weights_only=True, map_location='cpu'))


def validate_resume(state: Mapping[str, object], signature: dict[str, object], output: Path) -> None:
    if state.get('version') != WORKFLOW_VERSION or state.get('signature') != signature:
        raise ValueError('incompatible Flow/IQL checkpoint or changed data/configuration')
    if state.get('phase') == 'complete':
        if state.get('stage') != 'complete' or state.get('completed_stages') != list(STAGES):
            raise ValueError('inconsistent completed workflow checkpoint')
        if not (output / 'model' / 'model.pt').exists():
            raise ValueError('completed workflow export is missing; restore its output directory')


def save_training_state(
    path: Path, signature: dict[str, object], progress: Progress, model: FlowIQLModel,
    optimizers: Sequence[torch.optim.Optimizer],
    schedulers: Sequence[torch.optim.lr_scheduler.LRScheduler], *,
    ema: QTargetEMA[FlowIQLModel] | None, device: str, generator: torch.Generator,
) -> None:
    """Persist one completed update/stage boundary with every resumable stream."""
    atomic_save_checkpoint(path, dict(
        version=WORKFLOW_VERSION, signature=signature, stage=progress.stage,
        epoch=progress.epoch, update_index=progress.update_index,
        global_updates=progress.global_updates, completed_stages=progress.completed_stages,
        history=progress.history, phase=progress.phase, model=model.state_dict(),
        validations=progress.validations,
        optimizers=[optimizer.state_dict() for optimizer in optimizers],
        schedulers=[scheduler.state_dict() for scheduler in schedulers],
        ema=ema.state_dict() if ema is not None else None,
        rng=torch.get_rng_state(), python_rng=random.getstate(), flow_rng=generator.get_state(),
        device_rng=(torch.mps.get_rng_state() if device == 'mps' else
                    torch.cuda.get_rng_state_all() if device == 'cuda' else None)))
