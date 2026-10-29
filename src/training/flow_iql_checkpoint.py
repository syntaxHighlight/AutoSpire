"""Identity-bound MLX training state at committed update and stage boundaries."""

import argparse
import random
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from importlib.metadata import version
from pathlib import Path

import mlx.core as mx
from mlx.optimizers.optimizers import Optimizer

from policy.contracts import schema_fingerprint
from policy.flow_iql import FlowIQLModel
from policy.iql import QTargetEMA
from policy.mlx_config import MODEL_VERSION
from training.config import resolved_config
from training.data.dataset import TraceDataset
from training.flow_iql_learning import BoundData, make_target
from training.mlx_checkpoint_storage import load, save
from training.model_setup import configure_model_runtime, model_config
from training.optimizers import LearningRateSchedule

WORKFLOW_VERSION = 'query-interleaved-flow-iql-mlx-training-v2'
CHECKPOINT_NAME = 'flow-iql-latest.safetensors'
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


def _key(value: object) -> mx.array:
    if not isinstance(value, mx.array) or value.shape != (2,) or value.dtype != mx.uint32:
        raise ValueError('invalid MLX random key checkpoint')
    return value


def global_random_key() -> mx.array:
    return _key(getattr(mx.random.state, '__getitem__')(0))


def restore_global_random_key(value: object) -> None:
    key = _key(value)
    high, low = key[0].item(), key[1].item()
    if not isinstance(high, int) or not isinstance(low, int):
        raise ValueError('invalid MLX global random key')
    mx.random.seed((high << 32) | low)


def model_weights(state: object, model: FlowIQLModel) -> list[tuple[str, mx.array]]:
    weights = _mapping(state)
    expected = model.parameter_arrays()
    if weights.keys() != expected.keys():
        raise ValueError('checkpoint model parameter names differ')
    result = []
    for name, value in weights.items():
        if (not isinstance(value, mx.array) or value.shape != expected[name].shape
                or value.dtype != expected[name].dtype):
            raise ValueError(f'checkpoint parameter shape/precision differs: {name}')
        result.append((name, value))
    return result


def _signature(args: argparse.Namespace, inputs: TraceDataset, data: BoundData,
               cohort: tuple[int, ...]) -> dict[str, object]:
    configuration = resolved_config(args)
    # Runtime resource budgets, including the allocator cache limit, do not
    # affect model or optimizer semantics and stay outside checkpoint identity.
    return dict(workflow=WORKFLOW_VERSION, model=asdict(model_config(args)),
                model_version=MODEL_VERSION, mlx_version=version('mlx'),
                vocabulary=inputs.vocabulary.fingerprint(), dataset=inputs.fingerprint,
                sidecar=data.sidecar_identity, train=cohort, dev=inputs.validation,
                split=inputs.partition, schema=schema_fingerprint(),
                training=configuration['training'], optimizer=configuration['optimizer'],
                lr_schedule=configuration['lr_schedule'], precision=args.precision,
                precision_policy='fp32-master-bf16-compute-v1',
                optimizer_semantics='native-mlx-v1',
                failure_policy='retain-last-complete-checkpoint',
                evaluation=configuration['evaluation'], device=args.device, smoke=bool(args.smoke))


def restore_training_state(
    state: Mapping[str, object], model: FlowIQLModel, optimizers: Sequence[Optimizer],
    schedulers: Sequence[LearningRateSchedule], *, args: argparse.Namespace,
) -> tuple[Progress, QTargetEMA[FlowIQLModel] | None]:
    """Restore after runtime, dtype and native schedules have been configured."""
    progress = Progress()
    stage = state['stage']
    if not isinstance(stage, str) or stage not in (*STAGES, 'complete'):
        raise ValueError('invalid workflow stage')
    progress.stage_index = (*STAGES, 'complete').index(stage)
    progress.epoch = _integer(state['epoch'])
    progress.update_index = _integer(state['update_index'])
    progress.global_updates = _integer(state['global_updates'])
    if state['completed_stages'] != list(STAGES[:progress.stage_index]):
        raise ValueError('inconsistent completed workflow stages')
    progress.completed_stages = list(STAGES[:progress.stage_index])
    phase = state['phase']
    if not isinstance(phase, str) or phase not in ('training', 'evaluation', 'complete'):
        raise ValueError('invalid workflow phase')
    progress.phase = phase
    for name in ('history', 'validations'):
        rows = state[name]
        if not isinstance(rows, list):
            raise ValueError('invalid workflow metric history')
        setattr(progress, name, [_mapping(item) for item in rows])
    if state['schedulers'] != [asdict(schedule) for schedule in schedulers]:
        raise ValueError('workflow scheduler configuration differs')
    saved_optimizers = state['optimizers']
    if not isinstance(saved_optimizers, list) or len(saved_optimizers) != len(optimizers):
        raise ValueError('workflow optimizer state differs')
    model.load_weights(model_weights(state['model'], model), strict=True)
    for optimizer, saved in zip(optimizers, saved_optimizers, strict=True):
        optimizer.state = _mapping(saved)
    ema = None
    if progress.stage_index >= 2:
        ema = make_target(model, args)
        configure_model_runtime(ema.target, args)
        saved_ema = _mapping(state['ema'])
        ema.target.load_weights(model_weights(saved_ema['parameters'], ema.target), strict=True)
        ema.restore_metadata(saved_ema['metadata'])
    elif state['ema'] is not None:
        raise ValueError('checkpoint has a target before value warmup completed')
    model.policy.commit_training_key(_key(state['flow_rng']))
    model.policy._weight_version = _integer(state['weight_version'])
    python_rng = state['python_rng']
    if not isinstance(python_rng, tuple):
        raise ValueError('invalid workflow Python RNG checkpoint')
    random.setstate(python_rng)
    # Target construction consumes the global stream, so restore it last.
    restore_global_random_key(state['rng'])
    return progress, ema


def load_checkpoint(path: Path) -> dict[str, object]:
    return load(path)


def _resume_identity(value: object) -> dict[str, object]:
    identity = _mapping(value)
    training = _mapping(identity.get('training'))
    loader = _mapping(training.get('loader'))
    # Scheduling neither samples data nor draws Flow noise. Keep JIT and every
    # other training option in the identity, including unknown future fields.
    for option in ('backend', 'workers', 'prefetch_batches'):
        loader.pop(option, None)
    training['loader'] = loader
    identity['training'] = training
    return identity


def validate_resume(state: Mapping[str, object], signature: dict[str, object], output: Path) -> None:
    if (state.get('version') != WORKFLOW_VERSION
            or _resume_identity(state.get('signature')) != _resume_identity(signature)):
        raise ValueError('incompatible Flow/IQL checkpoint or changed data/configuration')
    if state.get('phase') == 'complete':
        if state.get('stage') != 'complete' or state.get('completed_stages') != list(STAGES):
            raise ValueError('inconsistent completed workflow checkpoint')
        if not (output / 'model' / 'model.safetensors').exists():
            raise ValueError('completed workflow export is missing; restore its output directory')


def save_training_state(
    path: Path, signature: dict[str, object], progress: Progress, model: FlowIQLModel,
    optimizers: Sequence[Optimizer], schedulers: Sequence[LearningRateSchedule], *,
    ema: QTargetEMA[FlowIQLModel] | None,
) -> None:
    """Atomic native storage includes optimizer leaves, target and both MLX streams."""
    save(path, dict(version=WORKFLOW_VERSION, signature=signature, stage=progress.stage,
        epoch=progress.epoch, update_index=progress.update_index,
        global_updates=progress.global_updates, completed_stages=progress.completed_stages,
        history=progress.history, phase=progress.phase, model=model.parameter_arrays(),
        validations=progress.validations, weight_version=model.policy.weight_version,
        optimizers=[optimizer.state for optimizer in optimizers],
        schedulers=[asdict(schedule) for schedule in schedulers],
        ema=(dict(parameters=ema.parameter_arrays(), metadata=ema.metadata())
             if ema is not None else None), rng=global_random_key(),
        python_rng=random.getstate(), flow_rng=model.policy.training_key))
